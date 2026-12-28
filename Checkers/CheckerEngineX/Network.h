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
#include <bit>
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

constexpr static size_t ALIGNMENT = 64;

// Feature-transformer weights: loaded once, shared read-only by all threads.
// 8-bit input layer: when every input-layer weight of a loaded net fits into int8
// (nets trained with train_value.py / train_policy.py --ft8), the accumulator updates read
// an int8 copy of the weights (half the memory traffic, ~13-20 % more nodes/s) and widen
// it to int16; the result is bit-identical to the int16 path. false (MainEngine --ft16)
// forces the int16 path (check).
inline bool g_ft8_allowed = true;

// the vector operations of the accumulator update, 512 or 256 bit
namespace AccSimd {
#if defined(__AVX512BW__)
using V = __m512i;
constexpr int VN = 32;      // int16 per register
constexpr int ACC_REGS = 8; // registers per half and chunk (2 x 8 of 32)
inline V load(const void *p) { return _mm512_load_si512(p); }
inline void store(void *p, V v) { _mm512_store_si512(p, v); }
inline V set8(int x) { return _mm512_set1_epi8(static_cast<char>(x)); }
inline V set16(int x) { return _mm512_set1_epi16(static_cast<short>(x)); }
inline V add(V a, V b) { return _mm512_add_epi16(a, b); }
inline V sub(V a, V b) { return _mm512_sub_epi16(a, b); }
inline V xor_(V a, V b) { return _mm512_xor_si512(a, b); }
inline V maddubs(V a, V b) { return _mm512_maddubs_epi16(a, b); }
inline V unpacklo(V a, V b) { return _mm512_unpacklo_epi8(a, b); }
inline V unpackhi(V a, V b) { return _mm512_unpackhi_epi8(a, b); }
inline V max16(V a, V b) { return _mm512_max_epi16(a, b); }
inline V min16(V a, V b) { return _mm512_min_epi16(a, b); }
inline V mullo(V a, V b) { return _mm512_mullo_epi16(a, b); }
inline V srai7(V a) { return _mm512_srai_epi16(a, 7); }
inline V packus(V a, V b) { return _mm512_packus_epi16(a, b); }
#else
using V = __m256i;
constexpr int VN = 16;
constexpr int ACC_REGS = 4; // 2 x 4 of 16
inline V load(const void *p) { return _mm256_load_si256(static_cast<const V *>(p)); }
inline void store(void *p, V v) { _mm256_store_si256(static_cast<V *>(p), v); }
inline V set8(int x) { return _mm256_set1_epi8(static_cast<char>(x)); }
inline V set16(int x) { return _mm256_set1_epi16(static_cast<short>(x)); }
inline V add(V a, V b) { return _mm256_add_epi16(a, b); }
inline V sub(V a, V b) { return _mm256_sub_epi16(a, b); }
inline V xor_(V a, V b) { return _mm256_xor_si256(a, b); }
inline V maddubs(V a, V b) { return _mm256_maddubs_epi16(a, b); }
inline V unpacklo(V a, V b) { return _mm256_unpacklo_epi8(a, b); }
inline V unpackhi(V a, V b) { return _mm256_unpackhi_epi8(a, b); }
inline V max16(V a, V b) { return _mm256_max_epi16(a, b); }
inline V min16(V a, V b) { return _mm256_min_epi16(a, b); }
inline V mullo(V a, V b) { return _mm256_mullo_epi16(a, b); }
inline V srai7(V a) { return _mm256_srai_epi16(a, 7); }
inline V packus(V a, V b) { return _mm256_packus_epi16(a, b); }
#endif
} // namespace AccSimd

// Order of the accumulator values: within blocks of 2 registers (64 int16 with AVX-512, 32 with
// AVX2) the values lie as unpacklo / unpackhi_epi8 of the bytes would leave them. packus_epi16 of
// the two registers is the exact inverse, so the activation needs no permutation, and the int8
// weights (natural order) can be widened and added two features at a time (AccumulatorState::apply).
// Biases and int16 weights are brought into this order when they are loaded.
// natural index of the value at position i of the accumulator
constexpr int acc_index(int i) {
  constexpr int ACC_BLOCK = 2 * AccSimd::VN;
  const int in_block = i % ACC_BLOCK, half = ACC_BLOCK / 2;
  const int hi = in_block / half, lane = (in_block % half) / 8;
  return i - in_block + lane * 16 + hi * 8 + in_block % 8;
}

template <int OutDim> struct Accumulator {
  constexpr static int out_dimension = OutDim;
  static_assert(OutDim % (4 * AccSimd::VN) == 0);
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
  // Per perspective the accumulators of the last evaluated positions: the update starts from the one
  // with fewer changed pieces and overwrites the other. Two for the value net (-12 % changed pieces,
  // +2 % nodes/s); for the policy net two gained nothing, and four are too much for the L1 cache.
  static constexpr int KEEP = OutDim > 2048 ? 2 : 1;
  struct Kept {
    alignas(64) int16_t acc[KEEP][OutDim];
    Position pos[KEEP]; // from the perspective's view (black: flipped)
  };
  Kept kept[2]; // black, white
  static constexpr int SURE = 4; // indices taken from a word without looking at the count (apply)
  std::array<int, 32 + SURE> removed_features;
  std::array<int, 32 + SURE> active_features;

  // brings one perspective to the position `after` and writes the activated accumulator (OutDim / 2
  // bytes) to `activated`
  void update(const Accumulator<OutDim> &w, Color per, Position after, uint8_t *activated);

  void apply(const Accumulator<OutDim> &w, const int16_t *input, int16_t *output, Position before,
             Position after, uint8_t *activated);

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

  // the same for a list of quiet moves (128 outputs): logit[k] = output of liste[k]
  template <typename List> void eval_list(State &st, Position pos, const List &liste, int32_t *logit) const {
    static_assert(Out == 128 && !RES && !DUAL, "policy net only");
    const int bucket_index = pos.bucket_index<NUM_BUCKETS>();
    uint8_t *out = st.acc.forward(accumulator, st.input, pos);
    out = first_layer.forward(out, bucket_index, st.first_buffer, st.nnz);
    out = second_layer.forward(out, bucket_index, st.second_buffer);
    const bool flip = pos.color == BLACK;
    for (int k = 0; k < liste.length(); ++k)
      logit[k] = out_layer.forward_one(out, bucket_index, liste[k].policy_index(flip));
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
  for (Kept &h : kept)
    for (int k = 0; k < KEEP; ++k) {
      std::memcpy(h.acc[k], w.ft_biases, sizeof(h.acc[k]));
      h.pos[k] = Position{};
    }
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

  bool fits8 = true;
  for (size_t i = 0; i < size_t(120) * OutDim && fits8; ++i)
    fits8 = ft_weights[i] >= -128 && ft_weights[i] <= 127;
  if (fits8) {
    ft_weights8 = (int8_t *)std_aligned_alloc(ALIGNMENT, size_t(120) * OutDim);
    for (size_t i = 0; i < size_t(120) * OutDim; ++i)
      ft_weights8[i] = static_cast<int8_t>(ft_weights[i]);
  }

  // int16 weights and biases: accumulator order (acc_index); the int8 copy keeps the natural one
  for (int col = 0; col < 120; ++col) {
    int16_t *w = ft_weights + size_t(col) * OutDim;
    std::memcpy(col_buffer, w, OutDim * sizeof(int16_t));
    for (int i = 0; i < OutDim; ++i)
      w[i] = col_buffer[acc_index(i)];
  }
  std::memcpy(buffer_biases, ft_biases, OutDim * sizeof(int16_t));
  for (int i = 0; i < OutDim; ++i)
    ft_biases[i] = buffer_biases[acc_index(i)];
  free(col_buffer);
  free(buffer_biases);
}

template <int OutDim> Accumulator<OutDim>::~Accumulator() {
  std_aligned_free(ft_biases);
  std_aligned_free(ft_weights);
  std_aligned_free(ft_weights8);
}


template <int OutDim>
void AccumulatorState<OutDim>::apply(const Accumulator<OutDim> &w, const int16_t *input, int16_t *output,
                                     Position before, Position after, uint8_t *activated) {
  // assert(before.is_legal());
  // assert(after.is_legal());

  // The 120 features as bits of two words: own men 0..27, opponent's men 28..55, own kings 56..87,
  // opponent's kings 88..119. A fixed number of indices is taken from each word without a branch
  // (the counts change from update to update, a loop end is mispredicted most of the time).
  struct Bits128 {
    uint64_t lo, hi;
  };
  const auto features = [](const Position &p) {
    const uint32_t wk = p.WP & p.K, bk = p.BP & p.K;
    return Bits128{uint64_t((p.WP & ~p.K) >> 4) | uint64_t(p.BP & ~p.K) << 28 | uint64_t(wk) << 56,
                   uint64_t(wk >> 8) | uint64_t(bk) << 24};
  };
  const auto indices = [](uint64_t bits, int first, int *out) __attribute__((always_inline)) {
    const int n = std::popcount(bits);
    for (int k = 0; k < SURE; ++k) {
      out[k] = first + int(std::countr_zero(bits));
      bits &= bits - 1;
    }
    for (int k = SURE; k < n; ++k) {
      out[k] = first + int(std::countr_zero(bits));
      bits &= bits - 1;
    }
    return n;
  };
  const Bits128 old_f = features(before), new_f = features(after);
  int num_active = indices(new_f.lo & ~old_f.lo, 0, active_features.data());
  num_active += indices(new_f.hi & ~old_f.hi, 64, active_features.data() + num_active);
  int num_removed = indices(old_f.lo & ~new_f.lo, 0, removed_features.data());
  num_removed += indices(old_f.hi & ~new_f.hi, 64, removed_features.data() + num_removed);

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
  // Update and activation in one pass: chunks of R registers from both halves of the accumulator
  // (the activation multiplies the halves). Two int8 features per step: the bytes of both columns
  // interleaved, then maddubs with 1 adds them as int16 (a sum of two int8 cannot saturate). An
  // added and a removed feature left over are paired as a + ~r = a - r - 1, with 1 added first.
  using namespace AccSimd;
  constexpr int HALF = OutDim / 2, R = std::min(ACC_REGS, HALF / VN);
  static_assert(HALF % (R * VN) == 0 && R % 2 == 0);
  const bool int8 = w.use_int8();
  const bool odd_a = num_active & 1, odd_r = num_removed & 1;
  const V ones = set8(1), all = set8(-1), zero = set16(0), max_val = set16(127);
  const V fix = set16(int8 && odd_a && odd_r ? 1 : 0);
  const auto lo = [&](V a, V b) __attribute__((always_inline)) { return maddubs(ones, unpacklo(a, b)); };
  const auto hi = [&](V a, V b) __attribute__((always_inline)) { return maddubs(ones, unpackhi(a, b)); };
  const auto change8 = [&](V *r, const int8_t *base) __attribute__((always_inline)) {
    for (int f = 0; f + 1 < num_active; f += 2) {
      const int8_t *c0 = base + OutDim * active_features[f], *c1 = base + OutDim * active_features[f + 1];
      for (int i = 0; i < R; i += 2) {
        const V a = load(c0 + i * VN), b = load(c1 + i * VN);
        r[i] = add(r[i], lo(a, b));
        r[i + 1] = add(r[i + 1], hi(a, b));
      }
    }
    for (int f = 0; f + 1 < num_removed; f += 2) {
      const int8_t *c0 = base + OutDim * removed_features[f], *c1 = base + OutDim * removed_features[f + 1];
      for (int i = 0; i < R; i += 2) {
        const V a = load(c0 + i * VN), b = load(c1 + i * VN);
        r[i] = sub(r[i], lo(a, b));
        r[i + 1] = sub(r[i + 1], hi(a, b));
      }
    }
    if (odd_a && odd_r) {
      const int8_t *c0 = base + OutDim * active_features[num_active - 1];
      const int8_t *c1 = base + OutDim * removed_features[num_removed - 1];
      for (int i = 0; i < R; i += 2) {
        const V a = load(c0 + i * VN), b = xor_(load(c1 + i * VN), all);
        r[i] = add(r[i], lo(a, b));
        r[i + 1] = add(r[i + 1], hi(a, b));
      }
    } else if (odd_a) {
      const int8_t *c0 = base + OutDim * active_features[num_active - 1];
      for (int i = 0; i < R; i += 2) {
        const V a = load(c0 + i * VN);
        r[i] = add(r[i], lo(a, zero));
        r[i + 1] = add(r[i + 1], hi(a, zero));
      }
    } else if (odd_r) {
      const int8_t *c0 = base + OutDim * removed_features[num_removed - 1];
      for (int i = 0; i < R; i += 2) {
        const V a = load(c0 + i * VN);
        r[i] = sub(r[i], lo(a, zero));
        r[i + 1] = sub(r[i + 1], hi(a, zero));
      }
    }
  };
  const auto change16 = [&](V *r, const int16_t *base) __attribute__((always_inline)) {
    for (int f = 0; f < num_active; ++f) {
      const int16_t *col = base + OutDim * active_features[f];
      for (int i = 0; i < R; ++i)
        r[i] = add(r[i], load(col + i * VN));
    }
    for (int f = 0; f < num_removed; ++f) {
      const int16_t *col = base + OutDim * removed_features[f];
      for (int i = 0; i < R; ++i)
        r[i] = sub(r[i], load(col + i * VN));
    }
  };
  for (int k = 0; k < HALF; k += R * VN) {
    V a[R], b[R];
    for (int i = 0; i < R; ++i) {
      a[i] = add(load(input + k + i * VN), fix);
      b[i] = add(load(input + HALF + k + i * VN), fix);
    }
    if (int8) {
      change8(a, w.ft_weights8 + k);
      change8(b, w.ft_weights8 + HALF + k);
    } else {
      change16(a, w.ft_weights + k);
      change16(b, w.ft_weights + HALF + k);
    }
    for (int i = 0; i < R; ++i) {
      store(output + k + i * VN, a[i]);
      store(output + HALF + k + i * VN, b[i]);
    }
    // clamp to [0, 127], product of the halves / 128; the pack undoes the accumulator order
    const auto product = [&](int i) __attribute__((always_inline)) {
      const V x = min16(max16(a[i], zero), max_val), y = min16(max16(b[i], zero), max_val);
      return srai7(mullo(x, y));
    };
    for (int i = 0; i < R; i += 2)
      store(activated + k + i * VN, packus(product(i), product(i + 1)));
  }
}

template <int OutDim>
void AccumulatorState<OutDim>::update(const Accumulator<OutDim> &w, Color perp,
                                      Position after, uint8_t *activated) {
  Kept &h = kept[perp == WHITE];
  if (perp == BLACK)
    after = after.get_color_flip();
  int from = 0, to = 0;
  if constexpr (KEEP > 1) {
    const uint32_t kw = after.WP & after.K, kb = after.BP & after.K;
    const auto changed = [&](const Position &p) {
      const uint32_t pw = p.WP & p.K, pb = p.BP & p.K;
      return std::popcount(uint64_t(kw ^ pw) << 32 | (kb ^ pb)) +
             std::popcount(uint64_t((after.WP ^ kw) ^ (p.WP ^ pw)) << 32 | ((after.BP ^ kb) ^ (p.BP ^ pb)));
    };
    from = changed(h.pos[1]) < changed(h.pos[0]);
    to = 1 - from;
  }
  apply(w, h.acc[from], h.acc[to], h.pos[from], after, activated);
  h.pos[to] = after;
}

template <int OutDim>
uint8_t *AccumulatorState<OutDim>::forward(const Accumulator<OutDim> &w,
                                           uint8_t *in, const Position &next) {
  update(w, next.color, next, in);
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
