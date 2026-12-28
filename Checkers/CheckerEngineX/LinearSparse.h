
// #include "Network.h"

#ifndef LinearSp
#define LinearSp
#include "Bits.h"
#include "Simd.h"
#include "types.h"
#include <algorithm>
#include <cstdint>
#include <emmintrin.h>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <vector>
// for testing purposes

static constexpr int lsb_constexpr(std::uint32_t v) {
  int c = 0;
  if (!v)
    return 32;
  while (!(v & 1)) {
    v >>= 1;
    ++c;
  }
  return c;
}

alignas(64) static inline const
    std::array<std::array<std::uint16_t, 8>, 256> lookup_indices = []() {
      std::array<std::array<std::uint16_t, 8>, 256> v{};
      for (unsigned i = 0; i < 256; ++i) {
        std::uint64_t j = i, k = 0;
        while (j) {
          v[i][k++] = lsb_constexpr(j);
          j &= j - 1;
        }
      }
      return v;
    }();

template <int InDim>
void find_nnz_version3(int32_t *input, uint16_t *output, uint32_t &count_out) {

#if defined(__AVX512F__) && defined(__AVX512VL__)
  // 16 inputs per step: the indices of the non-zero ones, compressed (register form)
  if constexpr (InDim % 16 == 0) {
    uint32_t n = 0;
    __m512i idx = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m512i step = _mm512_set1_epi32(16);
    for (int i = 0; i < InDim; i += 16) {
      const __m512i v = _mm512_load_si512(input + i);
      const __mmask16 m = _mm512_test_epi32_mask(v, v);
      _mm256_storeu_si256(reinterpret_cast<__m256i *>(output + n),
                          _mm512_cvtepi32_epi16(_mm512_maskz_compress_epi32(m, idx)));
      n += Bits::pop_count(static_cast<uint32_t>(m));
      idx = _mm512_add_epi32(idx, step);
    }
    count_out = n;
    return;
  }
#endif
  auto *in = reinterpret_cast<const __m256i *>(input);
  constexpr auto num_chnks = InDim / 8;
  uint32_t count = 0;
  auto base = _mm_setzero_si128();
  const auto increment = _mm_set1_epi16(8);
  for (auto i = 0; i < num_chnks; ++i) {
#if defined(__AVX512VL__)
    const int nnz = _mm256_cmpgt_epi32_mask(_mm256_load_si256(in + i), _mm256_setzero_si256());
#else
    auto nnz = _mm256_movemask_ps(_mm256_castsi256_ps(
        _mm256_cmpgt_epi32(_mm256_load_si256(in + i), _mm256_setzero_si256())));
#endif

    const auto offsets =
        _mm_load_si128(reinterpret_cast<const __m128i *>(&lookup_indices[nnz]));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(output + count),
                     _mm_add_epi16(base, offsets));
    count += Bits::pop_count(nnz);
    base = _mm_add_epi16(base, increment);
  }
  count_out = count;
}

template <int InDim>
void find_nnz_version1(int32_t *input, uint16_t *output, uint32_t &count) {
  int nnz = 0;
  for (auto i = 0; i < InDim; ++i) {
    if (input[i] != 0) {
      output[nnz++] = i;
    }
  }
  count = nnz;
}

#define AVX256

template <int In, int Out, int NUM_BUCKETS> struct SparseLayer {
  static constexpr int InDim = In;
  static constexpr int OutDim = Out;
  static_assert(OutDim % 16 == 0);

  constexpr static int ceil_to_multi(int numToRound, int multiple) {
    if (multiple == 0)
      return numToRound;

    int remainder = numToRound % multiple;
    if (remainder == 0)
      return numToRound;

    return numToRound + multiple - remainder;
  }

#ifdef AVX256
  static constexpr int PadInDim = ceil_to_multi(InDim, 32);
  static constexpr int PadOutDim = ceil_to_multi(OutDim, 32);
  // placeholder
  static constexpr int CACHE_LINE_SIZE = 64;
  static constexpr int CHUNKSIZE = 4;
#endif

  alignas(CACHE_LINE_SIZE) int32_t biases[OutDim * NUM_BUCKETS];
  alignas(CACHE_LINE_SIZE) int8_t weights[PadInDim * OutDim * NUM_BUCKETS];
  // per-thread state passed to forward(): the int32 output buffer (PadOutDim)
  // and the nnz index buffer (NNZ_SIZE; find_nnz_version3 stores up to 16 indices
  // at a time, so it gets 16 entries of slack)
  static constexpr int NNZ_SIZE = InDim / CHUNKSIZE + 16;

  int get_weight_index(int index) {
    const int BLOCK_ROWS = OutDim;
    const int BLOCK_COLS = CHUNKSIZE;

    const int ROW = index / PadInDim;
    const int COL = index % PadInDim;
    const int BLOCK_SIZE = BLOCK_ROWS * BLOCK_COLS;
    int NUM_ROW_BLOCKS = PadInDim / BLOCK_COLS;

    int row = ROW / BLOCK_ROWS;
    int col = COL / BLOCK_COLS;

    int block_row = ROW % BLOCK_ROWS;
    int block_col = COL % BLOCK_COLS;

    int out = (PadInDim / BLOCK_COLS) * row * BLOCK_SIZE + col * BLOCK_SIZE +
              block_row * BLOCK_COLS + block_col;
    return out;
  }

  static constexpr int get_weight_index_scrambled(int i) {
    return (i / CHUNKSIZE) % (PadInDim / CHUNKSIZE) * OutDim * CHUNKSIZE +
           i / PadInDim * CHUNKSIZE + i % CHUNKSIZE;
  }

  void load_params(std::istream &stream, std::vector<size_t> permutation) {
    for (auto k = 0; k < NUM_BUCKETS; ++k) {
      int8_t temp_weights[PadInDim * OutDim] = {0};

      for (auto i = 0; i < OutDim; ++i) {
        int8_t buffer_row[InDim];
        int8_t permuted_row[InDim];
        stream.read((char *)&buffer_row[0], sizeof(int8_t) * InDim);
        for (auto p = 0; p < InDim; ++p) {
          permuted_row[p] = buffer_row[permutation[p]];
        }
        for (auto j = 0; j < PadInDim; ++j) {
          int8_t weight;
          if (j < InDim) {
            weight = permuted_row[j];
          } else {
            weight = 0;
          }

          temp_weights[i * PadInDim + j] = weight;
        }
      }
      for (int i = 0; i < PadInDim * OutDim; ++i) {
        auto index = get_weight_index(i);
        weights[index + k * PadInDim * OutDim] = temp_weights[i];
      }
      stream.read((char *)&biases[0 + k * OutDim], sizeof(int32_t) * OutDim);
    }
  }

  auto *forward(uint8_t *input, int bucket_index, int32_t *buffer,
               uint16_t *nnz) const {
    const auto w_offset = bucket_index * PadInDim * OutDim;
    const auto b_offset = bucket_index * OutDim;
#if defined(__AVX512VNNI__)
    // 512 bit: one column (OutDim x 4 int8 = 128 bytes for OutDim 32) is OutDim / 16
    // zmm registers, the same bytes and order as the 256-bit path's OutDim / 8 ymm.
    // Four accumulator sets keep enough independent dpbusd in flight (latency 4-5, one or two
    // per cycle); integer sums, so the result is identical to the AVX2 path.
    {
      constexpr int R = OutDim / 16;
      __m512i acc0[R], acc1[R], acc2[R], acc3[R];
      const int32_t *input32 = reinterpret_cast<const int32_t *>(input);
      uint32_t count = 0;
      find_nnz_version3<InDim / CHUNKSIZE>(reinterpret_cast<int32_t *>(input), nnz, count);
      for (int k = 0; k < R; ++k) {
        acc0[k] = _mm512_loadu_si512(biases + b_offset + 16 * k);
        acc1[k] = acc2[k] = acc3[k] = _mm512_setzero_si512();
      }
      const int8_t *wb = weights + w_offset;
      uint32_t j = 0;
      const auto col = [&](uint32_t n) { return reinterpret_cast<const __m512i *>(wb + n * OutDim * CHUNKSIZE); };
      for (; j + 3 < count; j += 4) {
        const uint32_t i0 = nnz[j], i1 = nnz[j + 1], i2 = nnz[j + 2], i3 = nnz[j + 3];
        const __m512i in0 = _mm512_set1_epi32(input32[i0]), in1 = _mm512_set1_epi32(input32[i1]);
        const __m512i in2 = _mm512_set1_epi32(input32[i2]), in3 = _mm512_set1_epi32(input32[i3]);
        const __m512i *c0 = col(i0), *c1 = col(i1), *c2 = col(i2), *c3 = col(i3);
        for (int k = 0; k < R; ++k) {
          acc0[k] = _mm512_dpbusd_epi32(acc0[k], in0, _mm512_load_si512(c0 + k));
          acc1[k] = _mm512_dpbusd_epi32(acc1[k], in1, _mm512_load_si512(c1 + k));
          acc2[k] = _mm512_dpbusd_epi32(acc2[k], in2, _mm512_load_si512(c2 + k));
          acc3[k] = _mm512_dpbusd_epi32(acc3[k], in3, _mm512_load_si512(c3 + k));
        }
      }
      for (; j + 1 < count; j += 2) {
        const auto i0 = nnz[j], i1 = nnz[j + 1];
        const __m512i in0 = _mm512_set1_epi32(input32[i0]);
        const __m512i in1 = _mm512_set1_epi32(input32[i1]);
        const __m512i *c0 = reinterpret_cast<const __m512i *>(wb + i0 * OutDim * CHUNKSIZE);
        const __m512i *c1 = reinterpret_cast<const __m512i *>(wb + i1 * OutDim * CHUNKSIZE);
        for (int k = 0; k < R; ++k) {
          acc0[k] = _mm512_dpbusd_epi32(acc0[k], in0, _mm512_load_si512(c0 + k));
          acc1[k] = _mm512_dpbusd_epi32(acc1[k], in1, _mm512_load_si512(c1 + k));
        }
      }
      if (j < count) {
        const auto i0 = nnz[j];
        const __m512i in0 = _mm512_set1_epi32(input32[i0]);
        const __m512i *c0 = reinterpret_cast<const __m512i *>(wb + i0 * OutDim * CHUNKSIZE);
        for (int k = 0; k < R; ++k)
          acc0[k] = _mm512_dpbusd_epi32(acc0[k], in0, _mm512_load_si512(c0 + k));
      }
      for (int k = 0; k < R; ++k)
        _mm512_storeu_si512(buffer + 16 * k,
                            _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32(acc0[k], acc1[k]),
                                                               _mm512_add_epi32(acc2[k], acc3[k])), 6));
      auto *out = input + PadInDim;
      Simd::clipped8<PadOutDim>(&buffer[0], out);
      return out;
    }
#endif
    // number of output registers for avx2

    constexpr auto numRegs = OutDim / 8;
    __m256i out_regs[numRegs];
    int32_t *input32 = reinterpret_cast<int32_t *>(input);

    // computing nonzero-input-indices

    uint32_t count = 0;
    find_nnz_version3<InDim / CHUNKSIZE>(input32, nnz, count);

    // loading the biases
    const __m256i *biasvec =
        reinterpret_cast<const __m256i *>(biases + b_offset);
    for (auto i = 0; i < numRegs; ++i) {
      out_regs[i] = biasvec[i];
    }

    uint32_t j = 0;
#if defined(__AVXVNNI__)
    // a second accumulator set: vpdpbusd has a latency of 4-5 cycles, one or two start per cycle
    __m256i second[numRegs];
    for (auto k = 0; k < numRegs; ++k)
      second[k] = _mm256_setzero_si256();
    for (; j + 1 < count; j += 2) {
      const auto in0 = _mm256_set1_epi32(input32[nnz[j]]), in1 = _mm256_set1_epi32(input32[nnz[j + 1]]);
      const __m256i *c0 = reinterpret_cast<const __m256i *>(&weights[nnz[j] * OutDim * CHUNKSIZE + w_offset]);
      const __m256i *c1 = reinterpret_cast<const __m256i *>(&weights[nnz[j + 1] * OutDim * CHUNKSIZE + w_offset]);
      for (auto k = 0; k < numRegs; ++k) {
        Simd::m256_add_dpbusd_epi32(out_regs[k], in0, c0[k]);
        Simd::m256_add_dpbusd_epi32(second[k], in1, c1[k]);
      }
    }
    for (auto k = 0; k < numRegs; ++k)
      out_regs[k] = _mm256_add_epi32(out_regs[k], second[k]);
#endif
    for (; j < count; ++j) {
      const auto i = nnz[j];
      const auto in = _mm256_set1_epi32(input32[i]);
      const __m256i *col = reinterpret_cast<const __m256i *>(
          &weights[i * OutDim * CHUNKSIZE + w_offset]);
      for (auto k = 0; k < numRegs; ++k) {
        Simd::m256_add_dpbusd_epi32(out_regs[k], in, col[k]);
      }
    }
    // copying to output buffer
    __m256i *outptr = reinterpret_cast<__m256i *>(buffer);
    for (auto k = 0; k < numRegs; ++k) {
      outptr[k] = _mm256_srai_epi32(out_regs[k], 6);
    }

    // computing the activation
    auto *out = input + PadInDim;
    Simd::clipped8<PadOutDim>(&buffer[0], out);
    return out;
    // activation and other things
  }
};

#endif // !LinearSp
