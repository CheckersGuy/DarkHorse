// CUDA kernels of the transformer back end (TfCuda.h). Compiled to PTX by tools/PtxGen (NVRTC); the engine
// embeds the PTX and loads it through the driver API. No CUDA headers are used: fp16 conversions and the
// tensor-core instructions are inline PTX.
//
// Data layout (all row-major): the residual stream h is fp32 [rows, dim] with rows = 32 * positions; every
// other activation is fp16 (bit patterns in unsigned short); GEMM weights are fp16 [outputs, inputs]; biases,
// layer-norm weights and the smolgen attention bias are fp32. All sums are accumulated in fp32.
//
// int8 products (OP_QGEMM; a net with NAME.q8, see TfWeights.h): the four big products of a block take their
// input as 8-bit codes and their weights as int8, on the tensor units' integer instruction (32 columns per
// step instead of 16, exact s32 sums). A code is written by whoever produces the product's input (layer norm,
// attention, the GELU after the first feed-forward product): clamp(round((v - m[c]) * r[c]), lo, hi) - lo, an
// unsigned byte whatever the range (lo = -127 or 0); the product's sums start at lo * (sum of the weight row),
// which takes the shift out again exactly. Its result is sum * scale[o] + bias[o] in fp32.

typedef unsigned short half_t;
typedef unsigned char u8;

#define INLINE static inline __attribute__((always_inline))
// The phases are functions of their own, called from the kernel's loop. The matrix product needs all 255
// registers a thread can have; inlined into the loop, every further value alive there (e.g. the chain of ops)
// made its inner loops spill (65 - 130 us per evaluation of 16 positions). Even so the loop must keep as
// little as it can alive across the calls: two more values (a side track's gate and its target, read before
// the block's barrier instead of after it) made the h product 2 us slower, its code unchanged.
#define PHASE static __attribute__((noinline))

INLINE float h2f(half_t h) {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
  return f;
}

INLINE half_t f2h(float f) {
  half_t h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
  return h;
}

INLINE float warp_sum(float v) {
  for (int s = 16; s > 0; s >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, s);
  return v;
}

// GELU = x Phi(x) without exp, division or branches (erff has all three and limited the write-out of the
// feed-forward product: the special-function units of an SM are few): Phi(y) = 0.5 + y P(u), y = x clamped to
// +-4.5, u = y^2 scaled to [-1, 1], P a polynomial of degree 9 (Chebyshev fit). Largest error of gelu 1.3e-4
// (for |x| > 11; below 2e-5 inside +-4.5), far below the rounding of the fp16 sums before it.
INLINE float gelu(float x) {
  const float y = fminf(fmaxf(x, -4.5f), 4.5f);
  const float u = fmaf(y * y, 0.09876543209876543f, -1.0f);
  float p = -2.340015935e-03f;
  p = fmaf(p, u, 5.168008903e-03f);
  p = fmaf(p, u, -5.251548121e-03f);
  p = fmaf(p, u, 9.293961459e-03f);
  p = fmaf(p, u, -1.902094059e-02f);
  p = fmaf(p, u, 2.905009692e-02f);
  p = fmaf(p, u, -4.010921159e-02f);
  p = fmaf(p, u, 5.460541989e-02f);
  p = fmaf(p, u, -7.719386095e-02f);
  p = fmaf(p, u, 1.569068459e-01f);
  return x * fmaf(y, p, 0.5f);
}
INLINE float silu(float x) { return x / (1.0f + expf(-x)); }

// =========================================================================================================
// The whole net as ONE kernel. One block per SM (grid = number of SMs, 8 warps each); the blocks walk
// through a list of phases (Op) together, with a barrier between phases, so nothing is paid per kernel launch.
// Measured on an RTX 3060 Ti: a kernel launch costs ~6 us (~1 us inside a CUDA graph), a barrier ~0.4 us.
//
// What the GEMM phases are built on (measurements, 2026-12-12):
//  * the four tensor units of an SM are fed by warps 0-3 and again by warps 4-7 (unit = warp number % 4);
//    two warps per unit keep it busy;
//  * a copy from global memory (L2 round trip ~500 cycles) runs in the background of ordinary instructions
//    but NOT of tensor instructions of the same warp: there its latency is simply added. So the two teams
//    of a block (warps 0-3, 4-7) copy at different times: team 0 fetches its half of the next chunk before
//    its tensor work, team 1 after, and each stalls while the other has the tensor units to itself;
//  * operands are staged in shared memory without padding, the 16-byte pieces of a row permuted by the row
//    number (no bank conflicts for the 8 x 8 matrix loads), in chunks of 64 columns, two buffers.
//
//  Memory synchronisation between the blocks. A block reads what blocks on OTHER SMs wrote in the phase
//  before, and it does so with ordinary ("weak") loads and stores, which by themselves promise nothing
//  across threads: an SM's L1 cache is private and is not told about other SMs' stores (measured: one block
//  rewriting a word 20,000 times, another reading it in a loop with a plain load: the reader kept the first
//  value; with a fence before each read it followed). The barrier therefore follows the two patterns of the
//  PTX memory model (PTX manual, "Memory Consistency Model"):
//    release: weak stores, memory fence, strong write (the atomic add to the phase counter);
//    acquire: strong read (the volatile load that sees the counter complete), memory fence, weak loads.
//  Every thread runs both fences; inside a block the counter's news travels through __syncthreads(). The
//  release fence was found the hard way (without it a few values of the next phase came from old data at
//  small batches); the acquire fence costs 15 us per evaluation (0.15 us per phase). Loading with
//  ld.global.cg (no L1 at all) instead was 45 us slower per batch of 16: the layer norms and the add-to-
//  stream products load many small pieces, and L1 fetches whole 128-byte lines for them.
//  PtxGen --global-loads-cg still makes the loads of the phase table itself bypass L1 (the host rewrites it).

enum { OP_EMBED = 1, OP_LN = 2, OP_GEMM = 3, OP_ATTN = 4, OP_POLICY = 5, OP_QGEMM = 6, OP_LN_MIX = 7 };
enum { EP_H16 = 0, EP_GELU = 1, EP_F32 = 2, EP_ADD = 3 };
enum { NTMAX = 8, MAX_ROUNDS = 16, HEADER = 256, BK = 64, SLOTS = 392, OP_PIECES = 15 }; // an Op: 15 x 16 bytes
// Tensor steps (16 columns each) of a matrix product summed in fp16 before the sum goes into the fp32 total.
// The tensor units are twice as fast with fp16 sums as with fp32 sums (RTX 3060 Ti: 38 against 19 TMAC/s; four
// warps saturate an SM either way). TensorRT's fp16 plans sum in fp16 throughout; here only short runs are, so
// the rounding stays near that of the fp16 activations themselves. Measured on the 8 x 512 net (largest / mean
// policy logit difference to the exact reference; ms per batch of 16): fp32 sums 0.015 / 0.00037, 1.52 ms;
// 2 steps 0.017 / 0.00051, 1.36; 4 steps 0.028 / 0.00064, 1.30; 8 steps 0.039 / 0.00082, 1.29; 16 steps
// 0.083 / 0.00083, 1.29.
#ifndef F16_STEPS
#define F16_STEPS 4
#endif
#ifndef STAGE_ROWS
#define STAGE_ROWS 256 // products with at least this many rows stage their fp16 results (gemm_store)
#endif
#if F16_STEPS != 2 && F16_STEPS != 4 // even, and a chunk (>= 64 columns = 4 steps) a multiple of it
#error F16_STEPS
#endif

// rows row0 .. row0 + rows1 + 1 (at most 256) x columns n0 .. n0 + 8 tiles, for wn warps side by side with up to
// nt column tiles each (the last ones may have fewer); nt == 0: nothing
struct Rect {
  unsigned short row0, n0;
  unsigned char rows1, nt, wn, tiles;
};

// One phase for one block (the host writes a table [phases][blocks])
struct Op {
  int type, epilogue, rows, n, k, rounds, i0, i1;
  unsigned long long p0, p1, p2, p3, p4, p5;
  Rect rect[MAX_ROUNDS];
  // A side track: some blocks run a sequence of ops of their own within one phase, beside the phase's op on
  // the other blocks (smolgen's small layers beside the q / k / v product).
  int chain;        // != 0: the block goes on with ops[chain] within the same phase
  int gate, gate_n; // gate != 0: but first waits at the counter sync[gate] for the gate_n blocks of its track
  int bi, bn;       // row-wise work: this block is number bi of the bn blocks that share the rows
  int pre;          // a product entered through a barrier: its first weights were fetched while waiting there
  int clo, chi;     // 8-bit codes as an output: the range of the codes (-127 .. 127 or 0 .. 255)
};

struct __align__(16) v4 {
  unsigned x, y, z, w;
};
struct __align__(16) f4 {
  float x, y, z, w;
};
struct __align__(8) f2 {
  float x, y;
};
struct __align__(8) u2 {
  unsigned x, y;
};

#define MMA(c, a, b)                                                                                                 \
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "           \
               "{%0,%1,%2,%3};\n"                                                                                   \
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])                                                      \
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]))

// the same with fp16 sums (two registers of two halfs each, in the order of the four fp32 sums): see F16_STEPS
#define MMA16(c, a, b)                                                                                               \
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"       \
               : "+r"(c[0]), "+r"(c[1])                                                                              \
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]))

// 16 rows x 8 columns from 32 unsigned 8-bit codes (a) times 32 int8 weights (b) per element, s32 sums. The
// registers hold the same bytes of the operands as for the fp16 instruction (two bytes there are one value).
#define MMAQ(c, a, b)                                                                                                \
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "             \
               "{%0,%1,%2,%3};\n"                                                                                   \
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])                                                      \
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]))

// the 8-bit code of a value (see "int8 products" at the top); round half to even, as the reference
INLINE unsigned code1(float v, float m, float r, float lo, float hi) {
  return (unsigned)(__float2int_rn(fminf(fmaxf((v - m) * r, lo), hi)) - (int)lo);
}
// two neighbouring columns; mr = their {m, r, m, r}
INLINE unsigned code2(float a, float b, float m0, float r0, float m1, float r1, float lo, float hi) {
  return code1(a, m0, r0, lo, hi) | (code1(b, m1, r1, lo, hi) << 8);
}

INLINE unsigned long long to_shared(const void *p) {
  unsigned long long s;
  asm("cvta.to.shared.u64 %0, %1;" : "=l"(s) : "l"(p));
  return s;
}
INLINE void cp_async16(void *shared_dst, const void *global_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"l"(to_shared(shared_dst)), "l"(global_src) : "memory");
}
INLINE void cp_async16s(unsigned long long shared_dst, const void *global_src) { // destination: a shared address
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"l"(shared_dst), "l"(global_src) : "memory");
}
INLINE void cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
INLINE void ldmatrix4(unsigned *r, const void *shared_row) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "l"(to_shared(shared_row)));
}
// the same with every 8 x 8 matrix transposed
INLINE void ldmatrix4t(unsigned *r, const void *shared_row) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "l"(to_shared(shared_row)));
}
INLINE unsigned pack2(float lo, float hi) { return (unsigned)f2h(lo) | ((unsigned)f2h(hi) << 16); }

// Called, not inlined: they are used at many places of the unrolled code.
static __attribute__((noinline)) unsigned gelu_pack2(float lo, float hi) { return pack2(gelu(lo), gelu(hi)); }
static __attribute__((noinline)) unsigned gelu_code2(float a, float b, float m0, float r0, float m1, float r1,
                                                     float lo, float hi) {
  return code2(gelu(a), gelu(b), m0, r0, m1, r1, lo, hi);
}
static __attribute__((noinline)) f4 silu4(f4 v) {
  v.x = silu(v.x);
  v.y = silu(v.y);
  v.z = silu(v.z);
  v.w = silu(v.w);
  return v;
}

// ---------------------------------------------------------------------------------------------------------
// h[row] = tok[tokens[row]] + sq[row % 32]     p0 tokens, p1 tok, p2 sq, p3 h; n = dim
PHASE void phase_embed(const Op *op) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, dim = op->n;
  const u8 *tokens = (const u8 *)op->p0;
  const float *tok = (const float *)op->p1, *sq = (const float *)op->p2;
  float *h = (float *)op->p3;
  for (int row = blockIdx.x * 8 + warp; row < op->rows; row += gridDim.x * 8) {
    const int kind = tokens[row] < 5 ? tokens[row] : 0, square = row & 31;
    for (int d = lane * 4; d < dim; d += 128) {
      const f4 a = *(const f4 *)(tok + kind * dim + d), b = *(const f4 *)(sq + square * dim + d);
      f4 s;
      s.x = a.x + b.x;
      s.y = a.y + b.y;
      s.z = a.z + b.z;
      s.w = a.w + b.w;
      *(f4 *)(h + (size_t)row * dim + d) = s;
    }
  }
}

// ---------------------------------------------------------------------------------------------------------
// Layer norm of the rows of x (fp32, n <= 1024 values, n a multiple of 128), optionally of silu(x), to fp16.
// p0 x, p1 weight, p2 bias, p3 y; i0 = 1: silu first. One warp per row, the row in registers.
// p4 != 0: the result also (p3 == 0: only) as 8-bit codes [rows, n], with p5 = {m, r} per column.
// i1 = 1: board mixing after the norm (train_transformer.py --canon c; rows = 32 square tokens per position):
//   y[t] (1 + w0) + sum_d w_d y[neighbour d of t], the weights [5, n] stored right after the bias (p2 + n). Up to
//   n = LN_MIX_SHARED_MAX the norms of a position go through shared memory (ln_mix_rows); wider rows (only
//   n > 768) recompute the neighbours' norms in the same warp (5 norms per row: ~+5 % per evaluation at n = 512).

// the diagonal neighbour of square token t (TfWeights.cpp tf_neighbour); -1 = off the board
INLINE int neighbour(int t, int d) {
  const int r = t >> 2, c = 2 * (t & 3) + ((r & 1) ? 0 : 1);
  const int nr = r + (d < 2 ? -1 : 1), nc = c + ((d & 1) ? 1 : -1);
  return (nr < 0 || nr > 7 || nc < 0 || nc > 7) ? -1 : nr * 4 + (nc >> 1);
}

// the norm of one row (this lane's four columns of every 128) into v
template <int CH>
INLINE void ln_one(const float *x, int row, int n, int act, const f4 (&ww)[CH], const f4 (&bb)[CH], f4 (&v)[CH]) {
#pragma unroll
  for (int i = 0; i < CH; ++i)
    v[i] = *(const f4 *)(x + (size_t)row * n + i * 128);
  if (act) {
#pragma unroll
    for (int i = 0; i < CH; ++i)
      v[i] = silu4(v[i]);
  }
  float sum = 0;
#pragma unroll
  for (int i = 0; i < CH; ++i)
    sum += (v[i].x + v[i].y) + (v[i].z + v[i].w);
  const float mean = warp_sum(sum) * (1.0f / n);
  float sq = 0;
#pragma unroll
  for (int i = 0; i < CH; ++i) {
    v[i].x -= mean;
    v[i].y -= mean;
    v[i].z -= mean;
    v[i].w -= mean;
    sq += (v[i].x * v[i].x + v[i].y * v[i].y) + (v[i].z * v[i].z + v[i].w * v[i].w);
  }
  const float inv = rsqrtf(warp_sum(sq) * (1.0f / n) + 1e-5f);
#pragma unroll
  for (int i = 0; i < CH; ++i) {
    v[i].x = v[i].x * inv * ww[i].x + bb[i].x;
    v[i].y = v[i].y * inv * ww[i].y + bb[i].y;
    v[i].z = v[i].z * inv * ww[i].z + bb[i].z;
    v[i].w = v[i].w * inv * ww[i].w + bb[i].w;
  }
}

// the result of one row: fp16 and / or 8-bit codes
template <int CH>
INLINE void ln_store(const f4 (&v)[CH], int row, int n, half_t *y, u8 *yq, bool fp, bool coded, const f4 (&qa)[CH],
                     const f4 (&qb)[CH], float clo, float chi) {
  if (fp) {
#pragma unroll
    for (int i = 0; i < CH; ++i) {
      u2 o;
      o.x = pack2(v[i].x, v[i].y);
      o.y = pack2(v[i].z, v[i].w);
      *(u2 *)(y + (size_t)row * n + i * 128) = o;
    }
  }
  if (coded) {
#pragma unroll
    for (int i = 0; i < CH; ++i)
      *(unsigned *)(yq + (size_t)row * n + i * 128) =
          code2(v[i].x, v[i].y, qa[i].x, qa[i].y, qa[i].z, qa[i].w, clo, chi) |
          (code2(v[i].z, v[i].w, qb[i].x, qb[i].y, qb[i].z, qb[i].w, clo, chi) << 16);
  }
}

// Board mixing with the norms of a whole position in shared memory (n <= LN_MIX_SHARED_MAX): one position per
// block at a time, every warp computes the norms of 4 of its 32 squares, then mixes the same 4. All threads of the
// block take part (__syncthreads), the last one before the op ends (the barrier's prefetch then reuses the memory).
// Few registers on purpose: the weights are read per row (from the cache), not held. Holding them like ln_rows
// (~100 registers) made ptxas spill in the matrix products of the whole kernel (every evaluation ~15 % slower).
enum { LN_MIX_SHARED_MAX = (2 * SLOTS * BK * 2) / (32 * 4) / 128 * 128 };
template <int CH>
INLINE void ln_mix_rows(const Op *op, unsigned char *sm) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = 128 * CH, act = op->i0;
  const float *x = (const float *)op->p0 + lane * 4, *w = (const float *)op->p1 + lane * 4,
              *b = (const float *)op->p2 + lane * 4;
  const float *mw = b + n;
  float *buf = (float *)(sm + HEADER) + lane * 4;
  half_t *y = (half_t *)op->p3 + lane * 4;
  u8 *yq = (u8 *)op->p4 + lane * 4;
  const float *qo = (const float *)op->p5 + lane * 8;
  const bool fp = op->p3 != 0, coded = op->p4 != 0;
  const float clo = (float)op->clo, chi = (float)op->chi;
  const int positions = op->rows >> 5;
  for (int p = op->bi; p < positions; p += op->bn) {
    const int base = p * 32;
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
      const int t = warp + 8 * k;
      f4 v[CH];
#pragma unroll
      for (int i = 0; i < CH; ++i)
        v[i] = *(const f4 *)(x + (size_t)(base + t) * n + i * 128);
      if (act) {
#pragma unroll
        for (int i = 0; i < CH; ++i)
          v[i] = silu4(v[i]);
      }
      float sum = 0;
#pragma unroll
      for (int i = 0; i < CH; ++i)
        sum += (v[i].x + v[i].y) + (v[i].z + v[i].w);
      const float mean = warp_sum(sum) * (1.0f / n);
      float sq = 0;
#pragma unroll
      for (int i = 0; i < CH; ++i) {
        v[i].x -= mean;
        v[i].y -= mean;
        v[i].z -= mean;
        v[i].w -= mean;
        sq += (v[i].x * v[i].x + v[i].y * v[i].y) + (v[i].z * v[i].z + v[i].w * v[i].w);
      }
      const float inv = rsqrtf(warp_sum(sq) * (1.0f / n) + 1e-5f);
#pragma unroll
      for (int i = 0; i < CH; ++i) {
        const f4 ww = *(const f4 *)(w + i * 128), bb = *(const f4 *)(b + i * 128);
        f4 o;
        o.x = v[i].x * inv * ww.x + bb.x;
        o.y = v[i].y * inv * ww.y + bb.y;
        o.z = v[i].z * inv * ww.z + bb.z;
        o.w = v[i].w * inv * ww.w + bb.w;
        *(f4 *)(buf + t * n + i * 128) = o;
      }
    }
    __syncthreads();
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
      const int t = warp + 8 * k, row = base + t;
#pragma unroll 1
      for (int i = 0; i < CH; ++i) { // 128 columns at a time: few values alive
        const f4 m0 = *(const f4 *)(mw + i * 128), a = *(const f4 *)(buf + t * n + i * 128);
        f4 v;
        v.x = a.x * (1.0f + m0.x);
        v.y = a.y * (1.0f + m0.y);
        v.z = a.z * (1.0f + m0.z);
        v.w = a.w * (1.0f + m0.w);
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          const int u = neighbour(t, d);
          if (u >= 0) {
            const f4 md = *(const f4 *)(mw + (size_t)(d + 1) * n + i * 128), o = *(const f4 *)(buf + u * n + i * 128);
            v.x += md.x * o.x;
            v.y += md.y * o.y;
            v.z += md.z * o.z;
            v.w += md.w * o.w;
          }
        }
        if (fp) {
          u2 o;
          o.x = pack2(v.x, v.y);
          o.y = pack2(v.z, v.w);
          *(u2 *)(y + (size_t)row * n + i * 128) = o;
        }
        if (coded) {
          const f4 qa = *(const f4 *)(qo + i * 256), qb = *(const f4 *)(qo + i * 256 + 4);
          *(unsigned *)(yq + (size_t)row * n + i * 128) =
              code2(v.x, v.y, qa.x, qa.y, qa.z, qa.w, clo, chi) | (code2(v.z, v.w, qb.x, qb.y, qb.z, qb.w, clo, chi) << 16);
        }
      }
    }
    __syncthreads();
  }
}

template <int CH>
INLINE void ln_rows(const Op *op) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = 128 * CH, act = op->i0, mix = op->i1;
  const float *x = (const float *)op->p0 + lane * 4, *w = (const float *)op->p1 + lane * 4,
              *b = (const float *)op->p2 + lane * 4;
  const float *mw = b + n; // board mixing weights [5, n] (mix only)
  half_t *y = (half_t *)op->p3 + lane * 4;
  u8 *yq = (u8 *)op->p4 + lane * 4;
  const bool fp = op->p3 != 0, coded = op->p4 != 0;
  const float clo = (float)op->clo, chi = (float)op->chi;
  const int rows = op->rows, step = op->bn * 8;
  int row = op->bi * 8 + warp;
  if (row >= rows)
    return;
  f4 ww[CH], bb[CH];
#pragma unroll
  for (int i = 0; i < CH; ++i) {
    ww[i] = *(const f4 *)(w + i * 128);
    bb[i] = *(const f4 *)(b + i * 128);
  }
  f4 qa[CH], qb[CH]; // {m, r} of this lane's four columns of every 128
  if (coded) {
    const float *qo = (const float *)op->p5 + lane * 8;
#pragma unroll
    for (int i = 0; i < CH; ++i) {
      qa[i] = *(const f4 *)(qo + i * 256);
      qb[i] = *(const f4 *)(qo + i * 256 + 4);
    }
  }
  for (; row < rows; row += step) {
    f4 v[CH];
    ln_one<CH>(x, row, n, act, ww, bb, v);
    if (mix) {
      const int t = row & 31, base = row - t;
#pragma unroll
      for (int i = 0; i < CH; ++i) {
        const f4 m0 = *(const f4 *)(mw + i * 128);
        v[i].x *= 1.0f + m0.x;
        v[i].y *= 1.0f + m0.y;
        v[i].z *= 1.0f + m0.z;
        v[i].w *= 1.0f + m0.w;
      }
      for (int d = 0; d < 4; ++d) { // the same for the whole warp (one row): no divergence
        const int u = neighbour(t, d);
        if (u < 0)
          continue;
        f4 o[CH];
        ln_one<CH>(x, base + u, n, act, ww, bb, o);
#pragma unroll
        for (int i = 0; i < CH; ++i) {
          const f4 md = *(const f4 *)(mw + (size_t)(d + 1) * n + i * 128);
          v[i].x += md.x * o[i].x;
          v[i].y += md.y * o[i].y;
          v[i].z += md.z * o[i].z;
          v[i].w += md.w * o[i].w;
        }
      }
    }
    ln_store<CH>(v, row, n, y, yq, fp, coded, qa, qb, clo, chi);
  }
}

// Straight-line code per width: with a test per 128 values the row's loads ran one after another.
// board mixing with the norms of a position in shared memory (OP_LN_MIX, n <= LN_MIX_SHARED_MAX): a phase of its
// own, not a branch in phase_ln, because a larger phase_ln changed the register allocation of the kernel's loop
// (every evaluation ~17 % slower, also of nets without mixing)
PHASE void phase_ln_mix(const Op *op, unsigned char *sm) {
  switch (op->n >> 7) {
  case 1: ln_mix_rows<1>(op, sm); break;
  case 2: ln_mix_rows<2>(op, sm); break;
  case 3: ln_mix_rows<3>(op, sm); break;
  case 4: ln_mix_rows<4>(op, sm); break;
  case 5: ln_mix_rows<5>(op, sm); break;
  default: ln_mix_rows<6>(op, sm); break;
  }
}

PHASE void phase_ln(const Op *op) {
  switch (op->n >> 7) {
  case 1: ln_rows<1>(op); break;
  case 2: ln_rows<2>(op); break;
  case 3: ln_rows<3>(op); break;
  case 4: ln_rows<4>(op); break;
  case 5: ln_rows<5>(op); break;
  case 6: ln_rows<6>(op); break;
  case 7: ln_rows<7>(op); break;
  default: ln_rows<8>(op); break;
  }
}

// ---------------------------------------------------------------------------------------------------------
// GEMM: out[row, o] = epilogue(sum_k x[row, k] w[o, k] + bias[o]) for the block's rectangles.
// p0 x fp16 [rows + 16 rows of padding, k], p1 w fp16 [n, k], p2 bias fp32 [n], p3 out, p4 a second output;
// k a multiple of the chunk length 1 << i1 (64 .. 1024: a chunk of the operands, i.e. the 16-row-rounded rows
// + the columns, times the chunk length, fits a buffer of SLOTS * 64 values), n of 8. Results are written for whole warps (32 rows): the outputs have room for the
// rows rounded up to 32.
// A rectangle is worked on by wm x wn warps (wm = ceil(rows / 32) along the rows, wn along the columns,
// wm wn <= 8), each with 32 rows x up to 8 nt columns (nt <= NTMAX tiles): warp w has rows 32 (w % wm) .. and columns
// n0 + 8 nt (w / wm) ..; the rectangle's operands take (rows rounded up to 16) + 8 tiles <= 384 rows of the
// shared buffers.
// Epilogues: EP_H16 fp16, columns < i0 (the cut) -> p3 [rows, cut], the others -> p4 [rows, n - cut] (cut = n
// for one output; the q / k / v projection has smolgen's compress projection appended); EP_GELU fp16 [rows, n]
// after gelu; EP_F32 fp32 [rows, n]; EP_ADD out += (fp32, rows in whole 32s).
INLINE void gemm_copy(half_t *buf, const half_t *x, const half_t *w, int K, int k0, int row0, int xrows, int n0,
                      int from, int to, int tid, int threads, int sh) {
  // piece p = slot p / ppr, piece p % ppr of the row. A thread's pieces are `threads` apart (a multiple of
  // ppr): the same piece of every row it copies, so the source just steps.
  const int psh = sh - 3, p0 = from + tid, piece = p0 & ((1 << psh) - 1), step = threads >> psh;
  int slot = p0 >> psh;
  const int send = (to - piece + (1 << psh) - 1) >> psh; // the first slot beyond this thread's pieces
  const int xend = send < xrows ? send : xrows;
  const unsigned long long base = to_shared(buf);
  const size_t sstep = (size_t)step * K * 2;
  if (slot < xend) {
    const char *src = (const char *)(x + (size_t)(row0 + slot) * K + k0 + piece * 8);
    do {
      cp_async16s(base + (unsigned)(((slot << sh) + ((piece ^ (slot & 7)) << 3)) << 1), src);
      src += sstep;
      slot += step;
    } while (slot < xend);
  }
  if (slot < send) {
    const char *src = (const char *)(w + (size_t)(n0 + slot - xrows) * K + k0 + piece * 8);
    do {
      cp_async16s(base + (unsigned)(((slot << sh) + ((piece ^ (slot & 7)) << 3)) << 1), src);
      src += sstep;
      slot += step;
    } while (slot < send);
  }
}

// The operands of a tensor step (16 columns from piece k of the chunk) from shared memory: the warp's 32 rows
// and its 8 NT columns.
template <int NT>
INLINE void gemm_operands(unsigned (&a)[2][4], unsigned (&b)[NT + 1][2], const half_t *buf, int aslot, int bslot,
                          int lane, int sh, int k) {
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int slot = aslot + 16 * i + (lane & 15), pc = k + (lane >> 4);
    ldmatrix4(a[i], buf + (slot << sh) + (pc ^ (slot & 7)) * 8);
  }
#pragma unroll
  for (int j = 0; j < NT; j += 2) {
    unsigned q[4];
    const int slot = bslot + 8 * j + (lane & 7) + (lane >> 4) * 8, pc = k + ((lane >> 3) & 1);
    ldmatrix4(q, buf + (slot << sh) + (pc ^ (slot & 7)) * 8);
    b[j][0] = q[0];
    b[j][1] = q[1];
    b[j + 1][0] = q[2];
    b[j + 1][1] = q[3];
  }
}

// A chunk (1 << sh columns) for a warp's 32 rows x 8 NT columns, in steps of 16 columns. One version per NT,
// chosen once per chunk: a test per tensor instruction costs about as much as the instruction. The steps sum
// in fp16 (h), F16_STEPS at a time, and those sums are added to the fp32 totals (c). NT <= NTMAX = 8: totals
// and fp16 sums of a warp's 2 x 8 tiles are 96 registers per thread; with 16 tiles the kernel ran out of
// registers (255) and spilled.
template <int NT>
INLINE void gemm_steps(float (&c)[2][NTMAX][4], const half_t *buf, int aslot, int bslot, int lane, int sh) {
  const int pieces = 1 << (sh - 3);
  unsigned h[2][NT][2];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j)
      h[i][j][0] = h[i][j][1] = 0;
  // The operands of a step are loaded one step ahead, while the tensor units work on the step before: a warp
  // that waits for its loads leaves its tensor unit idle (4 warps: 27 -> 31 TMAC/s of 38 in a loop like this).
  // Two sets of operand registers take turns, so nothing is moved. (A chunk is a multiple of F16_STEPS steps.)
  unsigned a[2][2][4], b[2][NT + 1][2];
  gemm_operands<NT>(a[0], b[0], buf, aslot, bslot, lane, sh, 0);
  for (int k = 0; k < pieces; k += 2 * F16_STEPS) {
#pragma unroll
    for (int u = 0; u < F16_STEPS; ++u) {
      const int next = k + 2 * u + 2;
      gemm_operands<NT>(a[(u + 1) & 1], b[(u + 1) & 1], buf, aslot, bslot, lane, sh, next < pieces ? next : 0);
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
          MMA16(h[i][j], a[u & 1][i], b[u & 1][j]);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) // the fp16 sums into the fp32 totals
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        c[i][j][0] += h2f((half_t)h[i][j][0]);
        c[i][j][1] += h2f((half_t)(h[i][j][0] >> 16));
        c[i][j][2] += h2f((half_t)h[i][j][1]);
        c[i][j][3] += h2f((half_t)(h[i][j][1] >> 16));
        h[i][j][0] = h[i][j][1] = 0;
      }
  }
}

// The results of a warp's tiles from the registers: row tile i, column tile j, rows g and g + 8 of the tile.
// The biases are all loaded before the first is used.
// fp32 results (EP_F32, EP_ADD) go straight to the output: 8 bytes per thread, a 32-byte sector per row and
// instruction. fp16 results (EP_H16, EP_GELU) would be 4 bytes per thread = half a sector per row, and an SM
// stores half sectors spread over 8 rows at only 6.5 GB/s (whole sectors: ~22 GB/s; measured into a 2.5 MB
// target that stays in the cache). So they are staged in shared memory (`res`: the rectangle's rows x columns,
// free after the last chunk) and gemm_flush writes them out in 16-byte pieces. Small products (res == 0) store
// them directly: there the two barriers of the staging cost more than the stores (batch of 1: +10 us).
INLINE void gemm_store(const Op *op, int row0, const float (&c)[2][NTMAX][4], int rbase, int nbase, int nt, int g,
                       int t, half_t *res, int rcols, int rn0) {
  const int N = op->n, kind = op->epilogue;
  const float *bias = (const float *)op->p2 + nbase + 2 * t;
  f2 bb[NTMAX];
#pragma unroll
  for (int j = 0; j < NTMAX; ++j)
    if (j < nt)
      bb[j] = *(const f2 *)(bias + 8 * j);
  __syncwarp();
  if (kind == EP_F32 || kind == EP_ADD) {
    float *to = (float *)op->p3 + (size_t)(row0 + rbase + g) * N + nbase + 2 * t;
#pragma unroll
    for (int j = 0; j < NTMAX; ++j)
      if (j < nt) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int s = 0; s < 2; ++s) {
            f2 o;
            o.x = c[i][j][2 * s] + bb[j].x;
            o.y = c[i][j][2 * s + 1] + bb[j].y;
            *(f2 *)(to + (size_t)(16 * i + 8 * s) * N + 8 * j) = o;
          }
      }
  } else if (!res && kind == EP_GELU) {
    half_t *to = (half_t *)op->p3 + (size_t)(row0 + rbase + g) * N + nbase + 2 * t;
#pragma unroll
    for (int j = 0; j < NTMAX; ++j)
      if (j < nt) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int s = 0; s < 2; ++s)
            *(unsigned *)(to + (size_t)(16 * i + 8 * s) * N + 8 * j) =
                gelu_pack2(c[i][j][2 * s] + bb[j].x, c[i][j][2 * s + 1] + bb[j].y);
      }
  } else if (!res) { // EP_H16: columns below the cut to p3 [rows, cut], the others to p4 [rows, N - cut]
    const int cut = op->i0;
    const size_t row = row0 + rbase + g;
#pragma unroll
    for (int j = 0; j < NTMAX; ++j)
      if (j < nt) {
        const int n = nbase + 8 * j + 2 * t;
        const bool low = n < cut;
        const size_t width = low ? cut : N - cut;
        half_t *to = (low ? (half_t *)op->p3 + n : (half_t *)op->p4 + (n - cut)) + row * width;
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int s = 0; s < 2; ++s)
            *(unsigned *)(to + (size_t)(16 * i + 8 * s) * width) =
                pack2(c[i][j][2 * s] + bb[j].x, c[i][j][2 * s + 1] + bb[j].y);
      }
  } else {
    half_t *to = res + (rbase + g) * rcols + (nbase - rn0) + 2 * t;
    if (kind == EP_GELU) {
#pragma unroll
      for (int j = 0; j < NTMAX; ++j)
        if (j < nt) {
#pragma unroll
          for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int s = 0; s < 2; ++s)
              *(unsigned *)(to + (16 * i + 8 * s) * rcols + 8 * j) =
                  gelu_pack2(c[i][j][2 * s] + bb[j].x, c[i][j][2 * s + 1] + bb[j].y);
        }
    } else {
#pragma unroll
      for (int j = 0; j < NTMAX; ++j)
        if (j < nt) {
#pragma unroll
          for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int s = 0; s < 2; ++s)
              *(unsigned *)(to + (16 * i + 8 * s) * rcols + 8 * j) =
                  pack2(c[i][j][2 * s] + bb[j].x, c[i][j][2 * s + 1] + bb[j].y);
        }
    }
  }
}

// The staged fp16 results of a rectangle (rows x 8 `tiles` columns in shared memory) to the output, by all
// threads of the block: a piece = 16 bytes = one tile of one row. EP_GELU: one output [rows, n]; EP_H16:
// columns below the cut (i0) to p3 [rows, cut], the others to p4 [rows, n - cut].
INLINE void gemm_flush(const Op *op, int row0, int n0, int tiles, int rows, const half_t *res) {
  const int N = op->n, cut = op->epilogue == EP_GELU ? N : op->i0, pieces = rows * tiles;
  half_t *low = (half_t *)op->p3, *high = (half_t *)op->p4;
  for (int p = threadIdx.x; p < pieces; p += 256) {
    const int row = p / tiles, n = n0 + 8 * (p - row * tiles);
    const v4 v = *(const v4 *)(res + p * 8);
    half_t *to = n < cut ? low + (size_t)(row0 + row) * cut + n : high + (size_t)(row0 + row) * (N - cut) + (n - cut);
    *(v4 *)to = v;
  }
}

PHASE void phase_gemm(const Op *op, unsigned char *sm) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, team = warp >> 2;
  const half_t *x = (const half_t *)op->p0, *w = (const half_t *)op->p1;
  const int K = op->k, sh = op->i1 & 15, chunks = K >> sh; // chunks of 1 << sh columns
  half_t *bufs = (half_t *)(sm + HEADER);
  enum { BUF = SLOTS * BK }; // halfs per buffer
#ifdef TF_LAB // development: parts switched off by i1 / 16 (1 results, 2 tensor work, 4 copies, 8 first copy)
  const int lab = op->i1 >> 4;
#else
  enum { lab = 0 };
#endif
  const bool staged = (op->epilogue == EP_H16 || op->epilogue == EP_GELU) && op->rows >= STAGE_ROWS;
  for (int round = 0; round < op->rounds; ++round) {
    const Rect r = op->rect[round];
    if (r.nt == 0)
      continue;
    const int rows = r.rows1 + 1, wm = (rows + 31) >> 5, active = wm * r.wn, xrows = (rows + 15) & ~15;
    const int wmi = warp % wm, wni = warp / wm;
    const int left = r.tiles - r.nt * wni, nt = left < r.nt ? left : r.nt; // this warp's column tiles
    const bool mine = warp < active && nt > 0;
    const int aslot = 32 * wmi, bslot = xrows + 8 * r.nt * wni, nbase = r.n0 + 8 * r.nt * wni;
    const int pieces = (xrows + 8 * r.tiles) << (sh - 3), half = (pieces + 1) / 2;
    const bool split = active > 4; // both teams multiply: each copies half; else the idle team copies all
    const int ct = (warp & 3) * 32 + lane;
    float c[2][NTMAX][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < NTMAX; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          c[i][j][e] = 0;
    if (mine && op->epilogue == EP_ADD) { // the sums start from the old values (rows in whole 32s)
      const float *old = (const float *)op->p3 + (size_t)(r.row0 + aslot + g) * op->n + nbase + 2 * t;
#pragma unroll
      for (int j = 0; j < NTMAX; ++j)
        if (j < nt) {
#pragma unroll
          for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int s = 0; s < 2; ++s) {
              const f2 o = *(const f2 *)(old + (size_t)(16 * i + 8 * s) * op->n + 8 * j);
              c[i][j][2 * s] = o.x;
              c[i][j][2 * s + 1] = o.y;
            }
        }
    }

    if (!(lab & 8)) // (round 0 of a product entered through a barrier: the columns are there, see gemm_prefetch)
      gemm_copy(bufs, x, w, K, 0, r.row0, xrows, r.n0, 0, op->pre && round == 0 ? xrows << (sh - 3) : pieces,
                threadIdx.x, 256, sh);
    cp_wait_all();
    __syncthreads();
    for (int chunk = 0; chunk < chunks; ++chunk) {
      const half_t *buf = bufs + (chunk & 1) * BUF;
      half_t *next = bufs + ((chunk + 1) & 1) * BUF;
      const bool fetch = chunk + 1 < chunks && !(lab & 4);
      const int k0 = (chunk + 1) << sh;
      if (fetch && (split ? team == 0 : team == 1)) {
        gemm_copy(next, x, w, K, k0, r.row0, xrows, r.n0, 0, split ? half : pieces, ct, 128, sh);
        cp_wait_all();
      }
      if (mine && !(lab & 2))
        switch (nt) {
        case 1: gemm_steps<1>(c, buf, aslot, bslot, lane, sh); break;
        case 2: gemm_steps<2>(c, buf, aslot, bslot, lane, sh); break;
        case 3: gemm_steps<3>(c, buf, aslot, bslot, lane, sh); break;
        case 4: gemm_steps<4>(c, buf, aslot, bslot, lane, sh); break;
        case 5: gemm_steps<5>(c, buf, aslot, bslot, lane, sh); break;
        case 6: gemm_steps<6>(c, buf, aslot, bslot, lane, sh); break;
        case 7: gemm_steps<7>(c, buf, aslot, bslot, lane, sh); break;
        default: gemm_steps<8>(c, buf, aslot, bslot, lane, sh); break;
        }
      if (fetch && split && team == 1) {
        gemm_copy(next, x, w, K, k0, r.row0, xrows, r.n0, half, pieces, ct, 128, sh);
        cp_wait_all();
      }
      __syncthreads();
    }
    if (mine && !(lab & 1))
      gemm_store(op, r.row0, c, aslot, nbase, nt, g, t, staged ? bufs : (half_t *)0, 8 * r.tiles, r.n0);
    if (staged && !(lab & 1)) { // (the last barrier of the chunk loop freed the shared buffers)
      __syncthreads();
      gemm_flush(op, r.row0, r.n0, r.tiles, 32 * wm, bufs);
      __syncthreads();
    }
    // (the last barrier of the chunk loop already freed the shared buffers for the next round)
  }
}

// ---------------------------------------------------------------------------------------------------------
// The same product with int8 operands (OP_QGEMM). p0 x: 8-bit codes [rows + 16, 2 k], p1 w: int8 [n, 2 k],
// p2 {scale, bias} fp32 per output, p5 the sums' start values s32 [n], p3 out; k = HALF the number of input
// columns: operands are staged and loaded exactly as for fp16 (a 16-byte piece holds 16 codes instead of 8
// values), and one tensor step takes two pieces = 32 columns.
// Epilogues: EP_H16 fp16 [rows, n]; EP_F32 fp32; EP_ADD out += (fp32); EP_GELU: gelu, then 8-bit codes [rows, n]
// for the next product, with p4 = {m, r} per output and the code range clo .. chi.
template <int NT>
INLINE void gemm_steps_q(int (&c)[2][NTMAX][4], const half_t *buf, int aslot, int bslot, int lane, int sh) {
  const int pieces = 1 << (sh - 3);
  unsigned a[2][2][4], b[2][NT + 1][2]; // operands loaded one step ahead, as gemm_steps
  gemm_operands<NT>(a[0], b[0], buf, aslot, bslot, lane, sh, 0);
  for (int k = 0; k < pieces; k += 8) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int next = k + 2 * u + 2;
      gemm_operands<NT>(a[(u + 1) & 1], b[(u + 1) & 1], buf, aslot, bslot, lane, sh, next < pieces ? next : 0);
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
          MMAQ(c[i][j], a[u & 1][i], b[u & 1][j]);
    }
  }
}

INLINE void gemm_store_q(const Op *op, int row0, const int (&c)[2][NTMAX][4], int rbase, int nbase, int nt, int g,
                         int t, unsigned char *res, int rcols, int rn0) {
  const int N = op->n, kind = op->epilogue;
  const float *qp = (const float *)op->p2 + 2 * (nbase + 2 * t);
  f4 sb[NTMAX]; // {scale, bias} of this thread's two columns of every tile
#pragma unroll
  for (int j = 0; j < NTMAX; ++j)
    if (j < nt)
      sb[j] = *(const f4 *)(qp + 16 * j);
  __syncwarp();
#define QV0(i, j, s) ((float)c[i][j][2 * (s)] * sb[j].x + sb[j].y)
#define QV1(i, j, s) ((float)c[i][j][2 * (s) + 1] * sb[j].z + sb[j].w)
  if (kind == EP_F32 || kind == EP_ADD) {
    float *to = (float *)op->p3 + (size_t)(row0 + rbase + g) * N + nbase + 2 * t;
    const bool add = kind == EP_ADD;
#pragma unroll
    for (int j = 0; j < NTMAX; ++j)
      if (j < nt) {
        f2 old[2][2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int s = 0; s < 2; ++s) {
            old[i][s].x = old[i][s].y = 0;
            if (add)
              old[i][s] = *(const f2 *)(to + (size_t)(16 * i + 8 * s) * N + 8 * j);
          }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int s = 0; s < 2; ++s) {
            f2 o;
            o.x = old[i][s].x + QV0(i, j, s);
            o.y = old[i][s].y + QV1(i, j, s);
            *(f2 *)(to + (size_t)(16 * i + 8 * s) * N + 8 * j) = o;
          }
      }
  } else if (kind == EP_H16) {
    half_t *to = res ? (half_t *)res + (rbase + g) * rcols + (nbase - rn0) + 2 * t
                     : (half_t *)op->p3 + (size_t)(row0 + rbase + g) * N + nbase + 2 * t;
    const size_t width = res ? rcols : N;
#pragma unroll
    for (int j = 0; j < NTMAX; ++j)
      if (j < nt) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int s = 0; s < 2; ++s)
            *(unsigned *)(to + (size_t)(16 * i + 8 * s) * width + 8 * j) = pack2(QV0(i, j, s), QV1(i, j, s));
      }
  } else { // EP_GELU: codes
    const float *qo = (const float *)op->p4 + 2 * (nbase + 2 * t);
    const float clo = (float)op->clo, chi = (float)op->chi;
    u8 *to = res ? res + (rbase + g) * rcols + (nbase - rn0) + 2 * t
                 : (u8 *)op->p3 + (size_t)(row0 + rbase + g) * N + nbase + 2 * t;
    const size_t width = res ? rcols : N;
#pragma unroll
    for (int j = 0; j < NTMAX; ++j)
      if (j < nt) {
        const f4 mr = *(const f4 *)(qo + 16 * j);
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int s = 0; s < 2; ++s)
            *(unsigned short *)(to + (size_t)(16 * i + 8 * s) * width + 8 * j) =
                (unsigned short)gelu_code2(QV0(i, j, s), QV1(i, j, s), mr.x, mr.y, mr.z, mr.w, clo, chi);
      }
  }
#undef QV0
#undef QV1
}

// the staged codes of a rectangle (rows x 8 `tiles` bytes in shared memory) to the output [rows, n]: a piece = 8
// bytes = one tile of one row
INLINE void gemm_flush_q(const Op *op, int row0, int n0, int tiles, int rows, const u8 *res) {
  const int N = op->n, pieces = rows * tiles;
  u8 *out = (u8 *)op->p3;
  for (int p = threadIdx.x; p < pieces; p += 256) {
    const int row = p / tiles, n = n0 + 8 * (p - row * tiles);
    *(unsigned long long *)(out + (size_t)(row0 + row) * N + n) = *(const unsigned long long *)(res + p * 8);
  }
}

PHASE void phase_gemm_q(const Op *op, unsigned char *sm) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, team = warp >> 2;
  const half_t *x = (const half_t *)op->p0, *w = (const half_t *)op->p1;
  const int K = op->k, sh = op->i1 & 15, chunks = K >> sh;
  half_t *bufs = (half_t *)(sm + HEADER);
  enum { BUF = SLOTS * BK };
  const bool staged = (op->epilogue == EP_H16 || op->epilogue == EP_GELU) && op->rows >= STAGE_ROWS;
  for (int round = 0; round < op->rounds; ++round) {
    const Rect r = op->rect[round];
    if (r.nt == 0)
      continue;
    const int rows = r.rows1 + 1, wm = (rows + 31) >> 5, active = wm * r.wn, xrows = (rows + 15) & ~15;
    const int wmi = warp % wm, wni = warp / wm;
    const int left = r.tiles - r.nt * wni, nt = left < r.nt ? left : r.nt;
    const bool mine = warp < active && nt > 0;
    const int aslot = 32 * wmi, bslot = xrows + 8 * r.nt * wni, nbase = r.n0 + 8 * r.nt * wni;
    const int pieces = (xrows + 8 * r.tiles) << (sh - 3), half = (pieces + 1) / 2;
    const bool split = active > 4;
    const int ct = (warp & 3) * 32 + lane;
    int c[2][NTMAX][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < NTMAX; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          c[i][j][e] = 0;
    if (mine) { // the sums' start values (they undo the shift of the codes)
      const int *init = (const int *)op->p5 + nbase + 2 * t;
#pragma unroll
      for (int j = 0; j < NTMAX; ++j)
        if (j < nt) {
          const u2 v = *(const u2 *)(init + 8 * j);
#pragma unroll
          for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int s = 0; s < 2; ++s) {
              c[i][j][2 * s] = (int)v.x;
              c[i][j][2 * s + 1] = (int)v.y;
            }
        }
    }
    gemm_copy(bufs, x, w, K, 0, r.row0, xrows, r.n0, 0, op->pre && round == 0 ? xrows << (sh - 3) : pieces,
              threadIdx.x, 256, sh);
    cp_wait_all();
    __syncthreads();
    for (int chunk = 0; chunk < chunks; ++chunk) {
      const half_t *buf = bufs + (chunk & 1) * BUF;
      half_t *next = bufs + ((chunk + 1) & 1) * BUF;
      const bool fetch = chunk + 1 < chunks;
      const int k0 = (chunk + 1) << sh;
      if (fetch && (split ? team == 0 : team == 1)) {
        gemm_copy(next, x, w, K, k0, r.row0, xrows, r.n0, 0, split ? half : pieces, ct, 128, sh);
        cp_wait_all();
      }
      if (mine)
        switch (nt) {
        case 1: gemm_steps_q<1>(c, buf, aslot, bslot, lane, sh); break;
        case 2: gemm_steps_q<2>(c, buf, aslot, bslot, lane, sh); break;
        case 3: gemm_steps_q<3>(c, buf, aslot, bslot, lane, sh); break;
        case 4: gemm_steps_q<4>(c, buf, aslot, bslot, lane, sh); break;
        case 5: gemm_steps_q<5>(c, buf, aslot, bslot, lane, sh); break;
        case 6: gemm_steps_q<6>(c, buf, aslot, bslot, lane, sh); break;
        case 7: gemm_steps_q<7>(c, buf, aslot, bslot, lane, sh); break;
        default: gemm_steps_q<8>(c, buf, aslot, bslot, lane, sh); break;
        }
      if (fetch && split && team == 1) {
        gemm_copy(next, x, w, K, k0, r.row0, xrows, r.n0, half, pieces, ct, 128, sh);
        cp_wait_all();
      }
      __syncthreads();
    }
    if (mine)
      gemm_store_q(op, r.row0, c, aslot, nbase, nt, g, t, staged ? (unsigned char *)bufs : (unsigned char *)0,
                   8 * r.tiles, r.n0);
    if (staged) {
      __syncthreads();
      if (op->epilogue == EP_GELU)
        gemm_flush_q(op, r.row0, r.n0, r.tiles, 32 * wm, (const u8 *)bufs);
      else
        gemm_flush(op, r.row0, r.n0, r.tiles, 32 * wm, bufs);
      __syncthreads();
    }
  }
}

// The weights of a product's first chunk (its first rectangle's columns) do not depend on the phase before:
// the block asks for them before it waits at the barrier (cp.async, the waits for them are the product's).
PHASE void gemm_prefetch(const Op *op, unsigned char *sm) {
  const Rect r = op->rect[0];
  if (op->rounds == 0 || r.nt == 0)
    return;
  const int sh = op->i1 & 15, rows = r.rows1 + 1, xrows = (rows + 15) & ~15;
  gemm_copy((half_t *)(sm + HEADER), (const half_t *)op->p0, (const half_t *)op->p1, op->k, 0, r.row0, xrows, r.n0,
            xrows << (sh - 3), (xrows + 8 * r.tiles) << (sh - 3), threadIdx.x, 256, sh);
}

// ---------------------------------------------------------------------------------------------------------
// Attention, one warp per (position, head), on the tensor units: scores = q k^T / sqrt(hd) + bias, softmax,
// out = weights . v. p0 qkv fp16 [rows, 3 dim] (queries | keys | values), p2 bias fp32 [positions * heads, 32,
// 32] (zeros without smolgen), p3 out fp16 [rows, dim]; i0 = dim, i1 = heads. Head size HD = 16 KS.
// p4 != 0: the output as 8-bit codes [rows, dim] instead, with p4 = {m, r} per column.
template <int KS>
PHASE void phase_attention(const Op *op, unsigned char *sm) {
  enum { HD = 16 * KS, NV = 2 * KS, PPR = HD / 8, REGION = 8192 };
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int dim = op->i0, heads = op->i1, items = (op->rows >> 5) * heads;
  const half_t *qkv = (const half_t *)op->p0;
  const float *bias = (const float *)op->p2;
  half_t *out = (half_t *)op->p3;
  unsigned char *mine = sm + HEADER + warp * REGION;
  half_t *sq = (half_t *)mine, *sk = (half_t *)(mine + 4096);
  const float scale = rsqrtf((float)HD);
  for (int item = blockIdx.x + gridDim.x * warp; item < items; item += gridDim.x * 8) {
    const int pos = item / heads, head = item % heads;
    // queries and keys of this head: 32 rows of HD halfs each (PPR pieces of 16 bytes), pieces permuted
#pragma unroll
    for (int p = lane; p < 32 * PPR; p += 32) {
      const int row = p / PPR, piece = p % PPR;
      const half_t *src = qkv + (size_t)(pos * 32 + row) * (3 * dim) + head * HD + piece * 8;
      const int at = row * HD + ((piece ^ row) & (PPR - 1)) * 8;
      cp_async16(sq + at, src);
      cp_async16(sk + at, src + dim);
    }
    cp_wait_all();
    __syncwarp();
    float s[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          s[i][j][e] = 0;
#pragma unroll
    for (int k = 0; k < PPR; k += 2) {
      unsigned a[2][4], b[4][2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int row = 16 * i + (lane & 15), pc = k + (lane >> 4);
        ldmatrix4(a[i], sq + row * HD + ((pc ^ row) & (PPR - 1)) * 8);
      }
#pragma unroll
      for (int j = 0; j < 4; j += 2) {
        unsigned q[4];
        const int row = 8 * j + (lane & 7) + (lane >> 4) * 8, pc = k + ((lane >> 3) & 1);
        ldmatrix4(q, sk + row * HD + ((pc ^ row) & (PPR - 1)) * 8);
        b[j][0] = q[0];
        b[j][1] = q[1];
        b[j + 1][0] = q[2];
        b[j + 1][1] = q[3];
      }
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
          MMA(s[i][j], a[i], b[j]);
    }
    __syncwarp();
    // the bias [32, 32] fp32 and the values [32, HD] fp16 of this head into the same region
    float *sb = (float *)mine;
    half_t *sv = (half_t *)(mine + 4096);
#pragma unroll
    for (int p = lane; p < 256; p += 32)
      cp_async16(sb + p * 4, bias + (size_t)item * 1024 + p * 4);
#pragma unroll
    for (int p = lane; p < 32 * PPR; p += 32) {
      const int row = p / PPR, piece = p % PPR;
      cp_async16(sv + row * HD + ((piece ^ row) & (PPR - 1)) * 8,
                 qkv + (size_t)(pos * 32 + row) * (3 * dim) + 2 * dim + head * HD + piece * 8);
    }
    cp_wait_all();
    __syncwarp();
    // softmax over the 32 keys of each query row: a row's values sit in the four lanes of a group
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float top = -1e30f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const f2 add = *(const f2 *)(sb + (16 * i + g + 8 * h) * 32 + 8 * j + 2 * t);
          s[i][j][2 * h] = s[i][j][2 * h] * scale + add.x;
          s[i][j][2 * h + 1] = s[i][j][2 * h + 1] * scale + add.y;
          top = fmaxf(top, fmaxf(s[i][j][2 * h], s[i][j][2 * h + 1]));
        }
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
        float sum = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          s[i][j][2 * h] = expf(s[i][j][2 * h] - top);
          s[i][j][2 * h + 1] = expf(s[i][j][2 * h + 1] - top);
          sum += s[i][j][2 * h] + s[i][j][2 * h + 1];
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        const float inv = 1.0f / sum;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          s[i][j][2 * h] *= inv;
          s[i][j][2 * h + 1] *= inv;
        }
      }
    // out = weights [32, 32] . values [32, HD]: the weights become the A operand straight from the registers,
    // the values are loaded transposed (B wants [output e][key token])
    float o[2][NV][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < NV; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          o[i][j][e] = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) { // two steps of 16 keys
      unsigned a[2][4], b[NV][2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        a[i][0] = pack2(s[i][2 * k][0], s[i][2 * k][1]);
        a[i][1] = pack2(s[i][2 * k][2], s[i][2 * k][3]);
        a[i][2] = pack2(s[i][2 * k + 1][0], s[i][2 * k + 1][1]);
        a[i][3] = pack2(s[i][2 * k + 1][2], s[i][2 * k + 1][3]);
      }
#pragma unroll
      for (int j = 0; j < NV; j += 2) {
        unsigned q[4];
        const int row = 16 * k + (lane & 7) + ((lane >> 3) & 1) * 8, pc = j + (lane >> 4);
        ldmatrix4t(q, sv + row * HD + ((pc ^ row) & (PPR - 1)) * 8);
        b[j][0] = q[0];
        b[j][1] = q[1];
        b[j + 1][0] = q[2];
        b[j + 1][1] = q[3];
      }
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < NV; ++j)
          MMA(o[i][j], a[i], b[j]);
    }
    if (op->p4) {
      const float *qo = (const float *)op->p4 + 2 * (head * HD + 2 * t);
      const float clo = (float)op->clo, chi = (float)op->chi;
      u8 *outq = (u8 *)op->p3;
#pragma unroll
      for (int j = 0; j < NV; ++j) {
        const f4 mr = *(const f4 *)(qo + 16 * j);
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h)
            *(unsigned short *)(outq + (size_t)(pos * 32 + 16 * i + g + 8 * h) * dim + head * HD + 8 * j + 2 * t) =
                (unsigned short)code2(o[i][j][2 * h], o[i][j][2 * h + 1], mr.x, mr.y, mr.z, mr.w, clo, chi);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < NV; ++j)
#pragma unroll
          for (int h = 0; h < 2; ++h)
            *(unsigned *)(out + (size_t)(pos * 32 + 16 * i + g + 8 * h) * dim + head * HD + 8 * j + 2 * t) =
                pack2(o[i][j][2 * h], o[i][j][2 * h + 1]);
    }
    __syncwarp();
  }
}

// ---------------------------------------------------------------------------------------------------------
// Policy head, one warp per position: out[pos, 32 from + to] = scale * pq[from] . pk[to] on the tensor units,
// and the value logit into out[pos, slot]. p0 pqk fp16 [rows, 2 P] (P = 64), p1 the value head's last hidden
// layer fp16 [positions, 128] (0: no value head), p2 its weights fp16 [128], p3 its bias fp32 [1], p4 out
// fp32 [positions, 1024]; i0 = P, i1 = slot. Categorical value head (n = N buckets, 2..128): p2 [N, 128], p3 [N];
// lane l computes the buckets l, l + 32, ...; the value is the logit of the softmax-weighted mean of the bucket
// centres (b + 0.5) / N.
PHASE void phase_policy(const Op *op) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int P = op->i0, slot = op->i1, positions = op->rows >> 5;
  const half_t *pqk = (const half_t *)op->p0, *vw = (const half_t *)op->p1, *v2w = (const half_t *)op->p2;
  float *out = (float *)op->p4;
  const float scale = rsqrtf((float)P);
  for (int pos = blockIdx.x + gridDim.x * warp; pos < positions; pos += gridDim.x * 8) {
    unsigned a[2][4][4], b[4][4][2]; // [tile][k16 step][register]
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (16 * k < P) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const half_t *p = pqk + (size_t)(pos * 32 + 16 * i + g) * (2 * P) + 16 * k + 2 * t;
          a[i][k][0] = *(const unsigned *)p;
          a[i][k][1] = *(const unsigned *)(p + (size_t)8 * 2 * P);
          a[i][k][2] = *(const unsigned *)(p + 8);
          a[i][k][3] = *(const unsigned *)(p + (size_t)8 * 2 * P + 8);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const half_t *p = pqk + (size_t)(pos * 32 + 8 * j + g) * (2 * P) + P + 16 * k + 2 * t;
          b[j][k][0] = *(const unsigned *)p;
          b[j][k][1] = *(const unsigned *)(p + 8);
        }
      }
    float value = 0;
    if (vw && op->n == 0) {
      const u2 x = *(const u2 *)(vw + (size_t)pos * 128 + lane * 4), y = *(const u2 *)(v2w + lane * 4);
      value = h2f((half_t)x.x) * h2f((half_t)y.x) + h2f((half_t)(x.x >> 16)) * h2f((half_t)(y.x >> 16)) +
              h2f((half_t)x.y) * h2f((half_t)y.y) + h2f((half_t)(x.y >> 16)) * h2f((half_t)(y.y >> 16));
      value = warp_sum(value) + *(const float *)op->p3;
    } else if (vw) { // categorical: up to 4 buckets per lane (at most 128, checked at load time)
      const int nb = op->n;
      const half_t *row = vw + (size_t)pos * 128;
      const float *bias = (const float *)op->p3;
      float z[4], mx = -1e30f;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int b = lane + 32 * r;
        z[r] = -1e30f;
        if (b < nb) {
          const half_t *wr = v2w + (size_t)b * 128;
          float acc = bias[b];
#pragma unroll 4
          for (int j = 0; j < 128; j += 8) { // 8 halves per 16-byte load; the row is the same for all lanes
            const v4 xv = *(const v4 *)(row + j), wv = *(const v4 *)(wr + j);
            const unsigned xs[4] = {xv.x, xv.y, xv.z, xv.w}, ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
            for (int e = 0; e < 4; ++e)
              acc += h2f((half_t)xs[e]) * h2f((half_t)ws[e]) + h2f((half_t)(xs[e] >> 16)) * h2f((half_t)(ws[e] >> 16));
          }
          z[r] = acc;
          mx = fmaxf(mx, acc);
        }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      float se = 0, sm = 0;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int b = lane + 32 * r;
        if (b < nb) {
          const float e = __expf(z[r] - mx);
          se += e;
          sm += e * ((b + 0.5f) / nb);
        }
      }
      const float pm = fminf(fmaxf(warp_sum(sm) / warp_sum(se), 1e-6f), 1.0f - 1e-6f);
      value = logf(pm) - log1pf(-pm);
    }
    float c[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          c[i][j][e] = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (16 * k < P) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int j = 0; j < 4; ++j)
            MMA(c[i][j], a[i][k], b[j][k]);
      }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          f2 o;
          o.x = c[i][j][2 * h] * scale;
          o.y = c[i][j][2 * h + 1] * scale;
          *(f2 *)(out + (size_t)pos * 1024 + (16 * i + g + 8 * h) * 32 + 8 * j + 2 * t) = o;
        }
    if (vw && lane == 0)
      out[(size_t)pos * 1024 + slot] = value;
  }
}

// ---------------------------------------------------------------------------------------------------------
// ops: [nops][blocks]; sync: one counter per phase, each launch adds `blocks` to every one of them (epoch =
// number of launches so far, counted from 1, so the counters never need a reset).
extern "C" __global__ void tf_forward(const Op *ops, int nops, unsigned *sync, unsigned epoch) {
  extern __shared__ __align__(16) unsigned char sm[];
  Op *op = (Op *)sm;
  const unsigned blocks = gridDim.x, target = epoch * blocks;
  if (threadIdx.x < OP_PIECES) // the block's first phase
    ((v4 *)sm)[threadIdx.x] = ((const v4 *)(ops + blockIdx.x))[threadIdx.x];
  __syncthreads();
  for (int i = 0; i < nops; ++i) {
    for (;;) { // the phase's op, then the ops chained to it (Op::chain)
      // acquire (see "Memory synchronisation" above): what the other blocks, or the host before the launch,
      // wrote is seen by this thread's loads from here on
      __threadfence();
      switch (op->type) {
      case OP_EMBED:
        phase_embed(op);
        break;
      case OP_LN:
        phase_ln(op);
        break;
      case OP_LN_MIX:
        phase_ln_mix(op, sm);
        break;
      case OP_GEMM:
        phase_gemm(op, sm);
        break;
      case OP_QGEMM:
        phase_gemm_q(op, sm);
        break;
      case OP_ATTN:
        if (op->i0 / op->i1 == 64)
          phase_attention<4>(op, sm);
        else
          phase_attention<2>(op, sm);
        break;
      case OP_POLICY:
        phase_policy(op);
        break;
      }
      // release: the op's stores must have reached global memory before any other block is told that the
      // phase (or the track's step) is over, and before this block's other warps read them in a chained op
      // (a store is done for its own thread at once, for the others only after it has left this SM's queues)
      __threadfence();
      const int chain = op->chain;
      __syncthreads(); // every thread of the block is done with the op
      if (!chain)
        break;
      if (threadIdx.x == 0 && op->gate) { // the track's barrier: like the phases' below, among its blocks only
        unsigned *at = sync + op->gate;
        const unsigned gate_target = epoch * (unsigned)op->gate_n;
        atomicAdd(at, 1u);
        while (*(volatile unsigned *)at != gate_target) {
        }
      }
      __syncthreads();
      if (threadIdx.x < OP_PIECES)
        ((v4 *)sm)[threadIdx.x] = ((const v4 *)(ops + chain))[threadIdx.x];
      __syncthreads();
    }
    // the barrier: this block is done; while the others finish it reads its next op and, for a product, asks
    // for the first weights
    const bool more = i + 1 < nops;
    if (threadIdx.x == 0)
      atomicAdd(sync + i, 1u);
    if (threadIdx.x < OP_PIECES && more)
      ((v4 *)sm)[threadIdx.x] = ((const v4 *)(ops + (size_t)(i + 1) * blocks + blockIdx.x))[threadIdx.x];
    __syncthreads();
    if (more && op->pre)
      gemm_prefetch(op, sm);
    if (threadIdx.x == 0)
      while (*(volatile unsigned *)(sync + i) != target) {
      }
    __syncthreads();
  }
}
