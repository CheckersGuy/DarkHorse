#include "TfCuda.h"

#include "CudaDriver.h"

// The kernels (tf_kernels.cu as PTX, made by tools/PtxGen) inside the program: CMake passes the file.
#ifdef DH_TF_PTX_FILE
#include "incbin.h"
INCBIN(dh_tf_ptx, DH_TF_PTX_FILE);
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <vector>

using cuda::DevicePtr;

namespace {

// ---- shared with tf_kernels.cu ------------------------------------------------------------------------
enum { OP_EMBED = 1, OP_LN = 2, OP_GEMM = 3, OP_ATTN = 4, OP_POLICY = 5, OP_QGEMM = 6, OP_LN_MIX = 7 };
enum { EP_H16 = 0, EP_GELU = 1, EP_F32 = 2, EP_ADD = 3 };
enum { NTMAX = 8, MAX_ROUNDS = 16, BK = 64, SLOTS = 392 };

struct Rect {
  uint16_t row0, n0;
  uint8_t rows1, nt, wn, tiles;
};

struct Op {
  int32_t type = 0, epilogue = 0, rows = 0, n = 0, k = 0, rounds = 0, i0 = 0, i1 = 0;
  uint64_t p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0;
  Rect rect[MAX_ROUNDS] = {};
  // a side track (see tf_kernels.cu)
  int32_t chain = 0;            // the block goes on with this op in the same phase (1 + index into Plan::extra,
                                // as an index into all ops once uploaded)
  int32_t gate = 0, gate_n = 0; // but first waits at this barrier counter for the gate_n blocks of its track
  int32_t bi = 0, bn = 1;       // row-wise work: block bi of the bn blocks sharing the rows
  int32_t pre = 0;              // a product entered through a barrier (set by upload_plan)
  int32_t clo = 0, chi = 0;     // 8-bit codes as an output: their range
};
static_assert(sizeof(Op) == 240, "Op must match tf_kernels.cu");
constexpr unsigned SHARED_BYTES = 256 + 2 * SLOTS * BK * 2; // the buffers on a 32-byte boundary: copies into them are ~2x faster

// ---- how a matrix product is cut into rectangles ---------------------------------------------------------
// A rectangle of 32 wm rows x `tiles` column tiles is worked on by wm x wn warps (tf_kernels.cu), its operands
// staged in shared memory in chunks of 1 << sh columns. The model below (cycles; RTX 3060 Ti measurements)
// only ranks the ways to cut: a tensor instruction takes ~16 cycles on one of the SM's four units (fp16 sums;
// ~32 with fp32 sums); a 16-byte
// piece copied into shared memory ~0.8 cycles; the copies of one team hide behind the other team's tensor
// work, but every chunk costs a barrier (~300 cycles) and a wait for the copy (~450).
struct Cut {
  int wm = 0, wn = 0, cols = 0, sh = 0; // warps along rows / columns, column ranges per band, chunk; 0 = choose
};

// buffer rows a rectangle needs: its rows in 16s + its columns; the tiles are read in pairs, so a warp with an
// odd number reads one tile beyond its own
int rect_slots(int rows, int tiles, int wn) {
  const int xrows = (rows + 15) & ~15, nt = (tiles + wn - 1) / wn, last = (tiles - 1) / nt;
  const int reach = nt * last + ((tiles - nt * last + 1) & ~1);
  return xrows + 8 * std::max(reach, tiles);
}

double rect_cycles(int rows, int tiles, int wn, int k, int sh) {
  const int wm = (rows + 31) / 32, active = wm * wn, xrows = (rows + 15) & ~15, nt = (tiles + wn - 1) / wn;
  const double pieces = (xrows + 8.0 * tiles) * (1 << (sh - 3)), steps = 1 << (sh - 4);
  const double tensor = (active > 4 ? 2 : 1) * steps * (2.0 * nt * 16 + (2 + (nt + 1) / 2) * 6);
  const double chunk = active > 4 ? std::max(tensor, pieces / 2 * 0.8 + 450 + tensor / 2)
                                  : std::max(tensor, pieces * 0.8 + 450);
  const int chunks = k >> sh;
  return pieces * 0.8 + 500 + (chunks - 1) * (chunk + 300) + tensor + 300 + 40.0 * nt * (active > 4 ? 2 : 1) + 600;
}

struct Cutting {
  std::vector<std::vector<Rect>> per_block; // [block][round]
  std::vector<int> sh;                      // [block] chunk length
  Cut cut;
  double cycles = 0;
  int tiles = 0, blocks = 0;        // of the part cut as `cut` says
  int tiles2 = 0, blocks2 = 0;      // the rest of the columns, cut as `cut2` says (cut_gemm)
  Cut cut2;
};

// rows x `tiles` column tiles from tile `tile0` on, for `blocks` blocks, every rectangle the same size
Cutting cut_uniform(int rows, int tiles, int k, int blocks, Cut forced = Cut(), int tile0 = 0) {
  Cutting best;
  best.tiles = tiles;
  best.blocks = blocks;
  best.cycles = 1e30;
  for (int sh = 6; sh <= 10; ++sh) {
    if (k % (1 << sh) || (forced.sh && sh != forced.sh))
      continue;
    const int room = (SLOTS * BK) >> sh; // buffer rows of a chunk
    for (int wn = 1; wn <= 8; wn *= 2)
      for (int wm = 1; wm * wn <= 8; ++wm) {
        if ((forced.wn && wn != forced.wn) || (forced.wm && wm != forced.wm))
          continue;
        if (wm > 1 && 32 * (wm - 1) >= rows)
          continue;
        const int band = std::min(32 * wm, rows), bands = (rows + 32 * wm - 1) / (32 * wm);
        for (int cols = (tiles + NTMAX * wn - 1) / (NTMAX * wn); cols <= tiles; ++cols) {
          if (forced.cols && cols != forced.cols)
            continue;
          const int most = (tiles + cols - 1) / cols, least = tiles / cols; // column tiles of a range
          if (rect_slots(band, most, wn) > room || rect_slots(band, least, wn) > room)
            continue;
          const int total = bands * cols, rounds = (total + blocks - 1) / blocks;
          if (rounds > MAX_ROUNDS)
            break;
          const double cycles = rounds * rect_cycles(band, most, wn, k, sh);
          if (cycles < best.cycles) {
            best.cycles = cycles;
            best.cut.wm = wm;
            best.cut.wn = wn;
            best.cut.cols = cols;
            best.cut.sh = sh;
          }
        }
      }
  }
  if (best.cycles >= 1e30)
    return best;
  const int wm = best.cut.wm, wn = best.cut.wn, cols = best.cut.cols, bands = (rows + 32 * wm - 1) / (32 * wm);
  best.per_block.assign(static_cast<size_t>(blocks), {});
  int at = 0;
  for (int c = 0; c < cols; ++c)
    for (int b = 0; b < bands; ++b, ++at) {
      const int t0 = static_cast<int>(static_cast<long long>(tiles) * c / cols),
                t1 = static_cast<int>(static_cast<long long>(tiles) * (c + 1) / cols);
      if (t1 == t0)
        continue;
      Rect r;
      r.row0 = static_cast<uint16_t>(32 * wm * b);
      r.rows1 = static_cast<uint8_t>(std::min(32 * wm, rows - 32 * wm * b) - 1);
      r.n0 = static_cast<uint16_t>(8 * (tile0 + t0));
      r.tiles = static_cast<uint8_t>(t1 - t0);
      r.wn = static_cast<uint8_t>(wn);
      r.nt = static_cast<uint8_t>((t1 - t0 + wn - 1) / wn);
      best.per_block[static_cast<size_t>(at % blocks)].push_back(r);
    }
  best.sh.assign(static_cast<size_t>(blocks), best.cut.sh);
  return best;
}

// rows x n (n = 8 tiles) for `blocks` blocks. Equal rectangles often leave blocks without work or with less
// (512 x 512 x 2048 on 38 blocks: 4 row bands x 8 column ranges of 8 tiles = 32 blocks); so the last few column
// tiles may go to a few blocks of their own, cut differently (the same product: 4 bands x 9 ranges of 7 tiles on
// 36 blocks, the 64th tile on two blocks of 256 rows).
Cutting cut_gemm(int rows, int n, int k, int blocks, Cut forced = Cut()) {
  const int tiles = n / 8;
  Cutting best = cut_uniform(rows, tiles, k, blocks, forced);
  if (forced.wm || forced.wn || forced.cols || forced.sh || (std::getenv("DH_TF_ONE_CUT") && *std::getenv("DH_TF_ONE_CUT") == '1'))
    return best;
  for (int t2 = 1; t2 <= std::min(16, tiles - 1); ++t2)
    for (int b2 = 1; b2 <= std::min(8, blocks - 1); ++b2) {
      const Cutting rest = cut_uniform(rows, t2, k, b2, Cut(), tiles - t2);
      if (rest.cycles >= best.cycles * 0.98)
        continue;
      Cutting main = cut_uniform(rows, tiles - t2, k, blocks - b2);
      if (main.cycles >= best.cycles * 0.98) // not for less than 2 %
        continue;
      main.cycles = std::max(main.cycles, rest.cycles);
      main.per_block.insert(main.per_block.end(), rest.per_block.begin(), rest.per_block.end());
      main.sh.insert(main.sh.end(), rest.sh.begin(), rest.sh.end());
      main.tiles2 = t2;
      main.blocks2 = b2;
      main.cut2 = rest.cut;
      best = std::move(main);
    }
  return best;
}

struct Gemm {
  int epilogue = EP_H16;
  DevicePtr x = 0, w = 0, b = 0, out = 0, out2 = 0;
  int rows = 0, n = 0, k = 0, i0 = 0;
  Cut cut;
  // int8 operands (OP_QGEMM): x codes, w int8, b = {scale, bias} per output, k = half the input columns
  bool q = false;
  DevicePtr init = 0, qo = 0; // the sums' start values; EP_GELU: {m, r} of the codes it writes
  int clo = 0, chi = 0;
};

struct TraceItem {
  std::string name;
  DevicePtr p = 0;
  bool half = false;
  size_t count = 0;
  bool code = false; // 8-bit codes (bytes); the trace gets byte + lo
  int lo = 0;
};

struct Phase {
  std::string name, note;
  std::vector<Op> ops; // one per block
  std::vector<TraceItem> trace;
  bool ok = true; // false: a matrix product could not be cut (a forced cut that does not fit)
};

struct Plan {
  std::vector<Phase> phases;
  std::vector<Op> extra; // ops that blocks run after their phase's op (Op::chain)
  int gates = 0;         // the side tracks' barrier counters, taken from the end of `sync`
  DevicePtr ops = 0;
  // The barrier counters, one per phase: every launch adds `blocks` to the counters of the phases it runs, so
  // they are in step (all at epoch x blocks) only while every launch runs the same number of phases. Each
  // plan has its own (plans differ in their number of phases), and they start again when that number
  // changes (the passes up to a phase, for traces and timings).
  DevicePtr sync = 0;
  unsigned epoch = 0;
  int synced = 0; // the number of phases the counters are in step for
};

struct LayerDev {
  DevicePtr n1w = 0, n1b = 0, qkvw = 0, qkvb = 0, projw = 0, projb = 0, n2w = 0, n2b = 0, ff1w = 0, ff1b = 0,
            ff2w = 0, ff2b = 0;
  DevicePtr sm_hw = 0, sm_hb = 0, sm_l1w = 0, sm_l1b = 0, sm_gw = 0, sm_gb = 0, sm_l2w = 0, sm_l2b = 0;
  // int8 operands of the products qkv, proj, ff1, ff2 (TfQSite): weights, {scale, bias} per output, start
  // values of the sums, {m, r} per input column, the input codes' range
  DevicePtr qw[5] = {}, qp[5] = {}, qinit[5] = {}, qo[5] = {}; // [4]: smolgen's compress projection (Impl::qc)
  int lo[5] = {}, hi[5] = {};
};

} // namespace

struct TfCuda::Impl {
  const cuda::Driver *d = nullptr;
  cuda::Device device = 0;
  cuda::Context context = nullptr;
  cuda::Module module = nullptr;
  cuda::Stream stream = nullptr;
  bool retained = false;
  std::vector<DevicePtr> allocations;
  std::string text; // description
  TfConfig cfg;
  int max_batch = 0, blocks = 0;

  cuda::Function k_forward = nullptr;

  // weights
  DevicePtr tok = 0, sq = 0, smol_gen = 0, normw = 0, normb = 0, pqkw = 0, pqkb = 0, v0w = 0, v0b = 0, v1w = 0,
            v1b = 0, v2w = 0, v2b = 0;
  std::vector<LayerDev> layers;
  // activations
  DevicePtr tokens = 0, h = 0, x = 0, qkv = 0, a = 0, f = 0, sc = 0, t1 = 0, g1 = 0, t2 = 0, g2 = 0,
            bias = 0, pqk = 0, u = 0, vw = 0, out = 0;
  bool q8 = false;                 // the four big products of a block with int8 operands
  bool qc = false;                 // and smolgen's compress projection, on the q / k / v product's codes
  DevicePtr xq = 0, aq = 0, fq = 0; // their inputs as 8-bit codes
  DevicePtr zeros = 0; // the bias of a matrix product without one
  DevicePtr scratch_x = 0, scratch_w = 0, scratch_out = 0; // scratch: bench_gemm
  size_t scratch_bytes = 0;
  unsigned sync_slots = 0;
  size_t l2_keep = 0; // bytes of the residual stream the L2 cache is asked to keep (0: none)
  // Tokens and results live in pinned host memory. If the driver maps it into the GPU's address space
  // (`mapped`), the kernel reads its tokens there and writes its results there, and an evaluation is one
  // kernel launch; otherwise they are copied to and from GPU memory around it.
  unsigned char *host_tokens = nullptr;
  float *host_out = nullptr;
  bool mapped = false;

  std::map<int, Plan> plans;
  std::map<std::vector<int>, Cutting> cuts;

  ~Impl() { release(); }

  void release() {
    if (!d || !context)
      return;
    d->cuCtxSetCurrent(context);
    if (stream)
      d->cuStreamSynchronize(stream);
    for (DevicePtr p : allocations)
      d->cuMemFree_v2(p);
    allocations.clear();
    plans.clear();
    if (host_tokens)
      d->cuMemFreeHost(host_tokens);
    if (host_out)
      d->cuMemFreeHost(host_out);
    host_tokens = nullptr;
    host_out = nullptr;
    if (stream)
      d->cuStreamDestroy_v2(stream);
    if (module)
      d->cuModuleUnload(module);
    stream = nullptr;
    module = nullptr;
    if (retained)
      d->cuDevicePrimaryCtxRelease_v2(device);
    retained = false;
    context = nullptr;
  }

  bool fail(std::string *error, const std::string &what, cuda::Result r = 0) {
    if (error)
      *error = r ? what + ": " + d->error_text(r) : what;
    return false;
  }

  bool alloc(DevicePtr &p, size_t bytes, std::string *error) {
    const cuda::Result r = d->cuMemAlloc_v2(&p, bytes ? bytes : 4);
    if (r)
      return fail(error, "GPU memory allocation of " + std::to_string(bytes) + " bytes", r);
    allocations.push_back(p);
    return true;
  }

  // zeroed (a GEMM reads up to 15 rows past its operand). In the stream, as every memset here: the plain
  // cuMemsetD8 returns before the memory is set and runs outside the stream (which is non-blocking), so a
  // kernel launched right after it could start first. Done when this returns (uploads may follow).
  bool alloc_zero(DevicePtr &p, size_t bytes, std::string *error) {
    if (!alloc(p, bytes, error))
      return false;
    cuda::Result r = d->cuMemsetD8Async(p, 0, bytes ? bytes : 4, stream);
    if (!r)
      r = d->cuStreamSynchronize(stream);
    return r ? fail(error, "cuMemsetD8Async", r) : true;
  }

  bool upload_f32(DevicePtr &p, const std::vector<float> &v, std::string *error) {
    if (!alloc(p, v.size() * 4, error))
      return false;
    const cuda::Result r = d->cuMemcpyHtoD_v2(p, v.data(), v.size() * 4);
    return r ? fail(error, "upload", r) : true;
  }

  bool upload_h16(DevicePtr &p, const std::vector<float> &v, std::string *error) {
    std::vector<uint16_t> half(v.size());
    for (size_t i = 0; i < v.size(); ++i)
      half[i] = tf_float_to_half(v[i]);
    if (!alloc(p, half.size() * 2, error))
      return false;
    const cuda::Result r = d->cuMemcpyHtoD_v2(p, half.data(), half.size() * 2);
    return r ? fail(error, "upload", r) : true;
  }

  bool upload_raw(DevicePtr &p, const void *data, size_t bytes, size_t spare, std::string *error) {
    if (!alloc_zero(p, bytes + spare, error))
      return false;
    const cuda::Result r = d->cuMemcpyHtoD_v2(p, data, bytes);
    return r ? fail(error, "upload", r) : true;
  }

  bool upload_q(LayerDev &l, int i, const TfQSite &q, std::string *error) {
    std::vector<float> qp(static_cast<size_t>(q.n) * 2), qo(static_cast<size_t>(q.k) * 2);
    std::vector<int32_t> init(static_cast<size_t>(q.n));
    for (int o = 0; o < q.n; ++o) {
      long long sum = 0;
      for (int j = 0; j < q.k; ++j)
        sum += q.w[static_cast<size_t>(o) * q.k + j];
      init[static_cast<size_t>(o)] = static_cast<int32_t>(q.lo * sum); // the codes are stored as code - lo
      qp[2 * static_cast<size_t>(o)] = q.oscale[static_cast<size_t>(o)];
      qp[2 * static_cast<size_t>(o) + 1] = q.bias[static_cast<size_t>(o)];
    }
    for (int j = 0; j < q.k; ++j) {
      qo[2 * static_cast<size_t>(j)] = q.m[static_cast<size_t>(j)];
      qo[2 * static_cast<size_t>(j) + 1] = q.r[static_cast<size_t>(j)];
    }
    l.lo[i] = q.lo;
    l.hi[i] = q.hi;
    return upload_raw(l.qw[i], q.w.data(), q.w.size(), static_cast<size_t>(16) * q.k, error) &&
           upload_raw(l.qp[i], qp.data(), qp.size() * 4, 64, error) &&
           upload_raw(l.qinit[i], init.data(), init.size() * 4, 64, error) &&
           upload_raw(l.qo[i], qo.data(), qo.size() * 4, 64, error);
  }

  bool function(cuda::Function &fn, const char *name, std::string *error) {
    const cuda::Result r = d->cuModuleGetFunction(&fn, module, name);
    return r ? fail(error, std::string("kernel ") + name, r) : true;
  }

  // ---- phases --------------------------------------------------------------------------------------------
  static TraceItem item(const std::string &name, DevicePtr p, bool half, size_t count) {
    TraceItem t;
    t.name = name;
    t.p = p;
    t.half = half;
    t.count = count;
    return t;
  }

  static TraceItem coded(const std::string &name, DevicePtr p, size_t count, int lo) {
    TraceItem t = item(name, p, false, count);
    t.code = true;
    t.lo = lo;
    return t;
  }

  // The number of blocks for smolgen's side track at a batch of n positions (0: its layers as phases).
  // Measured (us per evaluation against the layers as phases, 8 x 512, 38 SMs): 1 position -14 with 8 blocks,
  // 4 -30 (5 - 10 blocks), 8 -75 (8 - 10), 12 -68 (5), 16 -105 (4 - 8), 24 -66 (3 - 8), 32 -109 (3), 64 -90
  // (2 - 3). The track takes ~20 us however few positions there are (each step waits for memory a few times),
  // so at small batches it, not the product beside it, sets the phase's length and more blocks help it.
  // With int8 products the q / k / v product needs less time and the track sets the phase's length up to larger
  // batches (whole evaluation, us, by blocks 3 / 4 / 6 / 8 / 10 / 12 / 14 / 16: 16 positions 1120 1076 1064 1042
  // 1043 1038 1023 1053; 32: 1894 1798 1779 1791 1801 1809 1829 1864; 64: 3436 3337 3351 3381 3412 3447 3492 3555).
  int smol_side(int n) const {
    return q8 ? std::max(4, std::min(12, (192 + n / 2) / n)) : std::max(3, std::min(8, (64 + n / 2) / n));
  }

  Phase same(const std::string &name, const Op &op) {
    Phase p;
    p.name = name;
    p.ops.assign(static_cast<size_t>(blocks), op);
    for (int b = 0; b < blocks; ++b) {
      p.ops[static_cast<size_t>(b)].bi = b;
      p.ops[static_cast<size_t>(b)].bn = blocks;
    }
    return p;
  }

  // (use != 0: on the first `use` blocks only; codes != 0: the result also (y == 0: only) as 8-bit codes with
  // {m, r} per column at qo and the range lo .. hi)
  // mix = 1: board mixing after the norm (b then holds the bias and the mixing weights [5, n] after it)
  Phase ln(const std::string &name, DevicePtr in, DevicePtr w, DevicePtr b, DevicePtr y, int rows, int n, int act,
           int use = 0, DevicePtr codes = 0, DevicePtr qo = 0, int lo = 0, int hi = 0, int mix = 0) {
    Op op;
    // (the shared-memory path holds a position's 32 norms in fp32: n <= 768 with the kernel's 100 KB buffer)
    op.type = mix && n * 32 * 4 <= static_cast<int>(2 * SLOTS * BK * 2) ? OP_LN_MIX : OP_LN;
    op.rows = rows;
    op.n = n;
    op.i0 = act;
    op.i1 = mix;
    op.p0 = in;
    op.p1 = w;
    op.p2 = b;
    op.p3 = y;
    op.p4 = codes;
    op.p5 = qo;
    op.clo = lo;
    op.chi = hi;
    Phase p = same(name, op);
    if (use)
      for (int b = 0; b < blocks; ++b) {
        p.ops[static_cast<size_t>(b)].bn = use;
        if (b >= use)
          p.ops[static_cast<size_t>(b)] = Op();
      }
    if (y)
      p.trace.push_back(item(name, y, true, static_cast<size_t>(rows) * n));
    if (codes)
      p.trace.push_back(coded(name + "q", codes, static_cast<size_t>(rows) * n, lo));
    return p;
  }

  // one or more matrix products side by side, the blocks shared out by their work
  // the cut of a product is searched once (the search over two-part cuts takes some milliseconds)
  const Cutting &cut_cached(int rows, int n, int k, int share, const Cut &forced) {
    const std::vector<int> key = {rows, n, k, share, forced.wm, forced.wn, forced.cols, forced.sh};
    auto it = cuts.find(key);
    if (it == cuts.end())
      it = cuts.emplace(key, cut_gemm(rows, n, k, share, forced)).first;
    return it->second;
  }

  Phase gemm(const std::string &name, const std::vector<Gemm> &jobs, int use = 0) {
    Phase p;
    p.name = name;
    p.ops.assign(static_cast<size_t>(this->blocks), Op());
    const int blocks = use ? use : this->blocks; // the others stay free for the caller
    double work = 0;
    for (const Gemm &g : jobs)
      work += static_cast<double>(g.rows) * g.n * g.k;
    int first = 0;
    for (size_t j = 0; j < jobs.size(); ++j) {
      const Gemm &g = jobs[j];
      const int rest = static_cast<int>(jobs.size() - j - 1);
      int share = j + 1 == jobs.size() ? blocks - first
                                       : static_cast<int>(std::lround(blocks * (static_cast<double>(g.rows) * g.n * g.k) / work));
      share = std::max(1, std::min(share, blocks - first - rest));
      const Cutting &cutting = cut_cached(g.rows, g.n, g.k, share, g.cut);
      if (cutting.per_block.empty()) {
        p.ok = false;
        return p;
      }
      char note[200];
      std::snprintf(note, sizeof(note), "%s%dx%dx%d: %d blocks, %d rows x %d ranges, %d warps side by side, chunk %d",
                    j ? "; " : "", g.rows, g.n, g.k, cutting.blocks, 32 * cutting.cut.wm, cutting.cut.cols,
                    cutting.cut.wn, 1 << cutting.cut.sh);
      p.note += note;
      if (cutting.blocks2) {
        std::snprintf(note, sizeof(note), " + last %d columns: %d blocks, %d rows x %d ranges, %d side by side, chunk %d",
                      8 * cutting.tiles2, cutting.blocks2, 32 * cutting.cut2.wm, cutting.cut2.cols, cutting.cut2.wn,
                      1 << cutting.cut2.sh);
        p.note += note;
      }
      for (int b = 0; b < share; ++b) {
        Op &op = p.ops[static_cast<size_t>(first + b)];
        op.type = g.q ? OP_QGEMM : OP_GEMM;
        op.p5 = g.init;
        op.clo = g.clo;
        op.chi = g.chi;
        op.epilogue = g.epilogue;
        op.rows = g.rows;
        op.n = g.n;
        op.k = g.k;
        op.i0 = g.i0;
        op.p0 = g.x;
        op.p1 = g.w;
        op.p2 = g.b;
        op.p3 = g.out;
        op.p4 = g.q ? g.qo : g.out2;
        op.i1 = cutting.sh[static_cast<size_t>(b)];
        const std::vector<Rect> &mine = cutting.per_block[static_cast<size_t>(b)];
        op.rounds = static_cast<int32_t>(mine.size());
        for (size_t r = 0; r < mine.size(); ++r)
          op.rect[r] = mine[r];
      }
      first += share;
    }
    return p;
  }

  Gemm product(int epilogue, DevicePtr in, DevicePtr w, DevicePtr b, DevicePtr o, int rows, int n, int k) {
    Gemm g;
    g.epilogue = epilogue;
    g.x = in;
    g.w = w;
    g.b = b;
    g.out = o;
    g.rows = rows;
    g.n = n;
    g.k = k;
    g.i0 = n; // one output
    if (!b)
      g.b = zeros;
    return g;
  }

  // product `site` (TF_Q_...) of a layer with int8 operands; next: the codes it writes (EP_GELU) are the input of
  // that product
  Gemm qproduct(int epilogue, DevicePtr in, const LayerDev &l, int site, DevicePtr o, int rows, int n, int k,
                int next = -1) {
    Gemm g = product(epilogue, in, l.qw[site], l.qp[site], o, rows, n, k / 2);
    g.q = true;
    g.init = l.qinit[site];
    if (next >= 0) {
      g.qo = l.qo[next];
      g.clo = l.lo[next];
      g.chi = l.hi[next];
    }
    return g;
  }

  bool upload_plan(Plan &plan, std::string *error) {
    std::vector<Op> all;
    for (const Phase &p : plan.phases) {
      all.insert(all.end(), p.ops.begin(), p.ops.end());
      if (&p != &plan.phases[0] && !std::getenv("DH_TF_NO_PREFETCH")) // (development switch)
        for (size_t b = all.size() - p.ops.size(); b < all.size(); ++b)
          all[b].pre = all[b].type == OP_GEMM || all[b].type == OP_QGEMM;
    }
    const int base = static_cast<int>(all.size());
    all.insert(all.end(), plan.extra.begin(), plan.extra.end());
    for (Op &op : all)
      if (op.chain)
        op.chain += base - 1;
    if (!alloc(plan.ops, all.size() * sizeof(Op), error))
      return false;
    const cuda::Result r = d->cuMemcpyHtoD_v2(plan.ops, all.data(), all.size() * sizeof(Op));
    if (r)
      return fail(error, "upload", r);
    if (plan.phases.size() + static_cast<size_t>(plan.gates) > sync_slots)
      return fail(error, "too many phases");
    plan.epoch = 0;
    plan.synced = 0;
    return alloc_zero(plan.sync, static_cast<size_t>(sync_slots) * 4, error);
  }

  Plan *plan(int n, std::string *error) {
    auto found = plans.find(n);
    if (found != plans.end())
      return &found->second;
    Plan plan;
    std::vector<Phase> &ph = plan.phases;
    const int rows = 32 * n, D = cfg.dim, H = cfg.heads, F = cfg.ffw(), P = cfg.head_dim;
    const int C = cfg.smol_channels, SH = cfg.smol_hidden, SG = cfg.smol_gen;
    const size_t R = static_cast<size_t>(rows);
    {
      Op op;
      op.type = OP_EMBED;
      op.rows = rows;
      op.n = D;
      op.p0 = tokens;
      op.p1 = tok;
      op.p2 = sq;
      op.p3 = h;
      ph.push_back(same("embed", op));
      ph.back().trace.push_back(item("embed", h, false, R * D));
    }
    for (int li = 0; li < cfg.layers; ++li) {
      const LayerDev &l = layers[static_cast<size_t>(li)];
      const std::string L = "L" + std::to_string(li) + ".";
      const bool Q = q8;
      if (Q) // (smolgen's compress projection still reads the fp16 values)
        ph.push_back(ln(L + "x", h, l.n1w, l.n1b, C && !qc ? x : 0, rows, D, 0, 0, xq, l.qo[TF_Q_QKV], l.lo[TF_Q_QKV], l.hi[TF_Q_QKV]));
      else
        ph.push_back(ln(L + "x", h, l.n1w, l.n1b, x, rows, D, 0));
      // Smolgen's small layers depend only on x, so they need not wait for the q / k / v product: a few blocks
      // leave that product and run them beside it as a side track, a sequence of ops of their own (compress,
      // hidden, layer norm, generate, layer norm), each shared out among the track's blocks, with a barrier
      // among these blocks alone where a step reads what the step before wrote. Four phases less per layer.
      // The last layer (the shared one, heads x 1024 outputs per position) stays a phase of its own: its
      // output is too much for a few blocks to write.
      int side = 0;
      if (C) {
        const char *env = std::getenv("DH_TF_SMOL_SIDE"); // development: blocks for the track, 0 = phases
        side = env ? std::atoi(env) : smol_side(n);
        side = std::max(0, std::min(side, blocks / 2));
      }
      if (!side && Q) {
        std::vector<Gemm> jobs = {qproduct(EP_H16, xq, l, TF_Q_QKV, qkv, rows, 3 * D, D)};
        if (C)
          jobs.push_back(qc ? qproduct(EP_H16, xq, l, 4, sc, rows, C, D)
                            : product(EP_H16, x, l.qkvw + static_cast<size_t>(3 * D) * D * 2,
                                      l.qkvb + static_cast<size_t>(3 * D) * 4, sc, rows, C, D));
        ph.push_back(gemm(L + "qkv", jobs));
        ph.back().trace.push_back(item(L + "qkv", qkv, true, R * 3 * D));
        if (C)
          ph.back().trace.push_back(item(L + "smol_c", sc, true, R * C));
      } else if (!side) {
        Gemm g = product(EP_H16, x, l.qkvw, l.qkvb, qkv, rows, 3 * D + C, D);
        g.out2 = sc;
        g.i0 = 3 * D;
        ph.push_back(gemm(L + "qkv", {g}));
        ph.back().trace.push_back(item(L + "qkv", qkv, true, R * 3 * D));
        if (C)
          ph.back().trace.push_back(item(L + "smol_c", sc, true, R * C));
      } else {
        const Gemm g = Q ? qproduct(EP_H16, xq, l, TF_Q_QKV, qkv, rows, 3 * D, D)
                         : product(EP_H16, x, l.qkvw, l.qkvb, qkv, rows, 3 * D, D);
        const DevicePtr cw = l.qkvw + static_cast<size_t>(3 * D) * D * 2, // the compress rows of the matrix
                        cb = l.qkvb + static_cast<size_t>(3 * D) * 4;
        Phase p = gemm(L + "qkv", {g}, blocks - side);
        p.note += "; smolgen on " + std::to_string(side) + " blocks";
        std::vector<Phase> track;
        track.push_back(gemm("", {qc ? qproduct(EP_H16, xq, l, 4, sc, rows, C, D) : product(EP_H16, x, cw, cb, sc, rows, C, D)}, side));
        track.push_back(gemm("", {product(EP_F32, sc, l.sm_hw, l.sm_hb, t1, n, SH, 32 * C)}, side));
        track.push_back(ln("", t1, l.sm_l1w, l.sm_l1b, g1, n, SH, 1, side));
        track.push_back(gemm("", {product(EP_F32, g1, l.sm_gw, l.sm_gb, t2, n, H * SG, SH)}, side));
        track.push_back(ln("", t2, l.sm_l2w, l.sm_l2b, g2, n, H * SG, 1, side));
        std::vector<int32_t> gate(track.size() - 1); // every step reads what all blocks of the last wrote
        for (int32_t &g : gate)
          g = static_cast<int32_t>(sync_slots) - ++plan.gates;
        for (const Phase &t : track)
          p.ok = p.ok && t.ok;
        for (int s = 0; s < side; ++s) {
          const size_t at = static_cast<size_t>(blocks - side + s);
          p.ops[at] = track[0].ops[static_cast<size_t>(s)];
          int last = -1; // the step before: plan.extra[last], or the phase's op
          for (size_t j = 1; j < track.size(); ++j) {
            plan.extra.push_back(track[j].ops[static_cast<size_t>(s)]); // (may move the vector)
            Op &from = last < 0 ? p.ops[at] : plan.extra[static_cast<size_t>(last)];
            from.gate = gate[j - 1];
            from.gate_n = side;
            from.chain = static_cast<int32_t>(plan.extra.size());
            last = static_cast<int>(plan.extra.size()) - 1;
          }
        }
        ph.push_back(std::move(p));
        ph.back().trace.push_back(item(L + "qkv", qkv, true, R * 3 * D));
        ph.back().trace.push_back(item(L + "smol_c", sc, true, R * C));
        ph.back().trace.push_back(item(L + "smol_g1", g1, true, static_cast<size_t>(n) * SH));
        ph.back().trace.push_back(item(L + "smol_g2", g2, true, static_cast<size_t>(n) * H * SG));
        ph.push_back(gemm(L + "bias", {product(EP_F32, g2, smol_gen, 0, bias, n * H, 1024, SG)}));
        ph.back().trace.push_back(item(L + "bias", bias, false, static_cast<size_t>(n) * H * 1024));
      }
      if (C && !side) {
        ph.push_back(gemm(L + "smol_h", {product(EP_F32, sc, l.sm_hw, l.sm_hb, t1, n, SH, 32 * C)}));
        ph.push_back(ln(L + "smol_g1", t1, l.sm_l1w, l.sm_l1b, g1, n, SH, 1));
        ph.push_back(gemm(L + "smol_g", {product(EP_F32, g1, l.sm_gw, l.sm_gb, t2, n, H * SG, SH)}));
        ph.push_back(ln(L + "smol_g2", t2, l.sm_l2w, l.sm_l2b, g2, n, H * SG, 1));
        ph.push_back(gemm(L + "bias", {product(EP_F32, g2, smol_gen, 0, bias, n * H, 1024, SG)}));
        ph.back().trace.push_back(item(L + "bias", bias, false, static_cast<size_t>(n) * H * 1024));
      }
      {
        Op op;
        op.type = OP_ATTN;
        op.rows = rows;
        op.i0 = D;
        op.i1 = H;
        op.p0 = qkv;
        op.p2 = bias; // without smolgen it stays all zeros
        op.p3 = a;
        if (Q) { // the output as codes for the projection
          op.p3 = aq;
          op.p4 = l.qo[TF_Q_PROJ];
          op.clo = l.lo[TF_Q_PROJ];
          op.chi = l.hi[TF_Q_PROJ];
        }
        ph.push_back(same(L + "attn", op));
        if (Q)
          ph.back().trace.push_back(coded(L + "attnq", aq, R * D, l.lo[TF_Q_PROJ]));
        else
          ph.back().trace.push_back(item(L + "attn", a, true, R * D));
      }
      if (Q) {
        ph.push_back(gemm(L + "hmid", {qproduct(EP_ADD, aq, l, TF_Q_PROJ, h, rows, D, D)}));
        ph.back().trace.push_back(item(L + "hmid", h, false, R * D));
        ph.push_back(ln(L + "y", h, l.n2w, l.n2b, 0, rows, D, 0, 0, xq, l.qo[TF_Q_FF1], l.lo[TF_Q_FF1], l.hi[TF_Q_FF1],
                        cfg.mix_ffn ? 1 : 0));
        ph.push_back(gemm(L + "f", {qproduct(EP_GELU, xq, l, TF_Q_FF1, fq, rows, F, D, TF_Q_FF2)}));
        ph.back().trace.push_back(coded(L + "fq", fq, R * F, l.lo[TF_Q_FF2]));
        ph.push_back(gemm(L + "h", {qproduct(EP_ADD, fq, l, TF_Q_FF2, h, rows, D, F)}));
        ph.back().trace.push_back(item(L + "h", h, false, R * D));
        continue;
      }
      ph.push_back(gemm(L + "hmid", {product(EP_ADD, a, l.projw, l.projb, h, rows, D, D)}));
      ph.back().trace.push_back(item(L + "hmid", h, false, R * D));
      ph.push_back(ln(L + "y", h, l.n2w, l.n2b, x, rows, D, 0, 0, 0, 0, 0, 0, cfg.mix_ffn ? 1 : 0));
      ph.push_back(gemm(L + "f", {product(EP_GELU, x, l.ff1w, l.ff1b, f, rows, F, D)}));
      ph.back().trace.push_back(item(L + "f", f, true, R * F));
      ph.push_back(gemm(L + "h", {product(EP_ADD, f, l.ff2w, l.ff2b, h, rows, D, F)}));
      ph.back().trace.push_back(item(L + "h", h, false, R * D));
    }
    ph.push_back(ln("hn", h, normw, normb, x, rows, D, 0));
    {
      std::vector<Gemm> jobs = {product(EP_H16, x, pqkw, pqkb, pqk, rows, 2 * P, D)};
      if (cfg.value_head == 2)
        jobs.push_back(product(EP_GELU, x, v0w, v0b, u, rows, 32, D));
      ph.push_back(gemm("heads", jobs));
      ph.back().trace.push_back(item("pqk", pqk, true, R * 2 * P));
      if (cfg.value_head == 2)
        ph.back().trace.push_back(item("value_u", u, true, R * 32));
    }
    if (cfg.value_head == 2) {
      ph.push_back(gemm("value_w", {product(EP_GELU, u, v1w, v1b, vw, n, 128, 32 * 32)}));
      ph.back().trace.push_back(item("value_w", vw, true, static_cast<size_t>(n) * 128));
    }
    {
      Op op;
      op.type = OP_POLICY;
      op.rows = rows;
      op.i0 = P;
      op.i1 = cfg.value_slot;
      op.p0 = pqk;
      op.p1 = cfg.value_head == 2 ? vw : 0;
      op.n = cfg.value_bins; // categorical value head: buckets (0: one logit)
      op.p2 = v2w;
      op.p3 = v2b;
      op.p4 = out;
      ph.push_back(same("out", op));
      ph.back().trace.push_back(item("out", out, false, static_cast<size_t>(n) * TfConfig::OUTPUTS));
    }
    for (const Phase &p : plan.phases)
      if (!p.ok) {
        fail(error, "no way to cut the matrix product of phase " + p.name);
        return nullptr;
      }
    if (!upload_plan(plan, error))
      return nullptr;
    return &(plans[n] = std::move(plan));
  }

  // the first `count` phases of a plan
  // Asks the driver to keep the start of the residual stream in the L2 cache (the stream's access policy
  // window; the idea is Lc0's cache_opt), once at load time: up to a third of the cache = the first 16 positions
  // of an 8 x 512 net on 3 MB of L2. Every layer reads the stream four times and writes it twice while 6.7 MB of
  // weights pass through the cache. Measured on an RTX 3060 Ti: -1.0 % at a batch of 16, -1.3 % at 8 and 32,
  // nothing at 1, 4 and 64. More is worse: 2 MB kept cost +6 % at 32 and +16 % at 64, and every other buffer
  // (layer norm output, attention output, q/k/v, bias, feed-forward) was slower than no window.
  void keep_in_l2() {
    const size_t bytes = std::min(l2_keep, static_cast<size_t>(max_batch) * 32 * cfg.dim * 4);
    union {
      char pad[64]; // CUstreamAttrValue
      struct {
        void *base;
        size_t bytes;
        float hit_ratio;
        int hit, miss;
      } window; // CUaccessPolicyWindow
    } value;
    std::memset(&value, 0, sizeof(value));
    value.window.base = reinterpret_cast<void *>(h);
    value.window.bytes = bytes;
    value.window.hit_ratio = 1.0f;
    value.window.hit = 2; // CU_ACCESS_PROPERTY_PERSISTING
    if (d->cuStreamSetAttribute(stream, 1, &value)) // CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW
      l2_keep = 0;
  }

  cuda::Result launch(Plan &plan, int count) {
    if (count != plan.synced) { // see Plan::sync; in the stream, so before the kernel (see alloc_zero)
      const cuda::Result r = d->cuMemsetD8Async(plan.sync, 0, static_cast<size_t>(sync_slots) * 4, stream);
      if (r)
        return r;
      plan.epoch = 0;
      plan.synced = count;
    }
    ++plan.epoch;
    DevicePtr ops = plan.ops, counters = plan.sync;
    int nops = count;
    unsigned e = plan.epoch;
    void *pointers[] = {&ops, &nops, &counters, &e};
    return d->cuLaunchKernel(k_forward, static_cast<unsigned>(blocks), 1, 1, 256, 1, 1, SHARED_BYTES, stream, pointers,
                             nullptr);
  }

  bool download(const TraceItem &t, std::vector<float> &to, std::string *error) {
    cuda::Result r;
    to.resize(t.count);
    if (mapped && t.p == out) { // (the kernel wrote it into host memory)
      std::memcpy(to.data(), host_out, t.count * 4);
      return true;
    }
    if (t.code) {
      std::vector<uint8_t> raw(t.count);
      if ((r = d->cuMemcpyDtoH_v2(raw.data(), t.p, raw.size())))
        return fail(error, "trace download", r);
      for (size_t i = 0; i < t.count; ++i)
        to[i] = static_cast<float>(static_cast<int>(raw[i]) + t.lo);
      return true;
    }
    if (t.half) {
      std::vector<uint16_t> raw(t.count);
      if ((r = d->cuMemcpyDtoH_v2(raw.data(), t.p, raw.size() * 2)))
        return fail(error, "trace download", r);
      for (size_t i = 0; i < t.count; ++i)
        to[i] = tf_half_to_float(raw[i]);
      return true;
    }
    if ((r = d->cuMemcpyDtoH_v2(to.data(), t.p, t.count * 4)))
      return fail(error, "trace download", r);
    return true;
  }

  bool run(const unsigned char *in, int n, float *result, TfTrace *trace, std::string *error) {
    if (n < 1 || n > max_batch)
      return fail(error, "batch size out of range");
    cuda::Result r = d->cuCtxSetCurrent(context);
    if (r)
      return fail(error, "cuCtxSetCurrent", r);
    Plan *p = plan(n, error);
    if (!p)
      return false;
    const size_t rows = static_cast<size_t>(n) * TfConfig::TOKENS, outs = static_cast<size_t>(n) * TfConfig::OUTPUTS;
    std::memcpy(host_tokens, in, rows);
    if (!mapped && (r = d->cuMemcpyHtoDAsync_v2(tokens, host_tokens, rows, stream)))
      return fail(error, "token upload", r);
    const int count = static_cast<int>(p->phases.size());
    if (trace) { // the pass again up to each phase (the stream h is updated in place)
      for (int i = 0; i < count; ++i) {
        if (p->phases[static_cast<size_t>(i)].trace.empty())
          continue;
        if ((r = launch(*p, i + 1)) || (r = d->cuStreamSynchronize(stream)))
          return fail(error, "kernel (" + p->phases[static_cast<size_t>(i)].name + ")", r);
        for (const TraceItem &t : p->phases[static_cast<size_t>(i)].trace)
          if (!download(t, trace->tensors[t.name], error))
            return false;
      }
    }
    if ((r = launch(*p, count)))
      return fail(error, "kernel launch", r);
    if (!mapped && (r = d->cuMemcpyDtoHAsync_v2(host_out, out, outs * 4, stream)))
      return fail(error, "result download", r);
    if ((r = d->cuStreamSynchronize(stream)))
      return fail(error, "evaluation", r);
    std::memcpy(result, host_out, outs * 4);
    return true;
  }

  // fastest of `reps` runs of the first `count` phases, in microseconds
  double time_phases(Plan &p, int count, int reps) {
    double best = 1e30;
    for (int i = 0; i < reps; ++i) {
      d->cuStreamSynchronize(stream);
      const auto start = std::chrono::steady_clock::now();
      if (launch(p, count) || d->cuStreamSynchronize(stream))
        return -1;
      best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
    }
    return best;
  }
};

TfCuda::TfCuda() : impl(new Impl) {}
TfCuda::~TfCuda() = default;

int TfCuda::max_batch() const { return impl->max_batch; }
std::string TfCuda::description() const { return impl->text; }

bool TfCuda::evaluate(const unsigned char *tokens, int n, float *out, std::string *error) {
  return impl->run(tokens, n, out, nullptr, error);
}

bool TfCuda::evaluate_traced(const unsigned char *tokens, int n, float *out, TfTrace *trace, std::string *error) {
  return impl->run(tokens, n, out, trace, error);
}

std::vector<TfCudaPhase> TfCuda::profile(const unsigned char *tokens, int n, int reps) {
  std::vector<TfCudaPhase> result;
  Impl &m = *impl;
  std::vector<float> out(static_cast<size_t>(n) * TfConfig::OUTPUTS);
  if (!m.run(tokens, n, out.data(), nullptr, nullptr))
    return result;
  Plan *p = m.plan(n, nullptr);
  double before = m.time_phases(*p, 0, reps);
  for (size_t i = 0; i < p->phases.size(); ++i) {
    const double t = m.time_phases(*p, static_cast<int>(i) + 1, reps);
    result.push_back({p->phases[i].name, p->phases[i].note, t - before});
    before = t;
  }
  m.run(tokens, n, out.data(), nullptr, nullptr); // leaves the counters in step
  return result;
}

double TfCuda::bench_gemm(int rows, int n, int k, int wm, int wn, int cols, int reps, std::string *note) {
  Impl &m = *impl;
  if (m.d->cuCtxSetCurrent(m.context))
    return -1;
  const int copies = 17;
  // development: DH_TF_BENCH_COLD=1 gives every copy of the product its own weights, as the layers of a net
  // have (one set of weights stays in the L2 cache from copy to copy)
  const bool cold = std::getenv("DH_TF_BENCH_COLD") != nullptr;
  const size_t wbytes = (static_cast<size_t>(n) + 16) * k * 2;
  const size_t need = std::max({(static_cast<size_t>(rows) + 16) * k * 2, wbytes * (cold ? copies : 1),
                                (static_cast<size_t>(rows) + 32) * n * 4});
  if (need > m.scratch_bytes) {
    m.d->cuStreamSynchronize(m.stream);
    if (!m.alloc_zero(m.scratch_x, need, nullptr) || !m.alloc_zero(m.scratch_w, need, nullptr) ||
        !m.alloc_zero(m.scratch_out, need, nullptr))
      return -1;
    m.scratch_bytes = need;
  }
  const char *kind = std::getenv("DH_TF_BENCH_EP"); // development: 0 fp16, 1 gelu, 2 fp32 (default), 3 add
  Gemm g = m.product(kind ? std::atoi(kind) : EP_F32, m.scratch_x, m.scratch_w, 0, m.scratch_out, rows, n, k);
  if (std::getenv("DH_TF_BENCH_Q")) { // development: the product with int8 operands (k = input columns / 2; the
    g.q = true;                       // zeroed scratch memory serves as every table)
    g.b = g.init = g.qo = m.scratch_out; // (zeros; rewritten with results, which only changes the values)
    g.chi = 255;
  }
  g.cut.wm = wm;
  g.cut.wn = wn;
  g.cut.cols = cols;
  Plan plan;
  for (int i = 0; i < copies; ++i) {
    if (cold)
      g.w = m.scratch_w + wbytes * static_cast<size_t>(i);
    plan.phases.push_back(m.gemm("bench", {g}));
  }
  if (const char *kind = std::getenv("DH_TF_BENCH_TYPE")) // development: 0 = phases that do nothing
    for (Phase &ph : plan.phases)
      for (Op &op : ph.ops)
        op.type = std::atoi(kind);
  if (const char *lab = std::getenv("DH_TF_LAB")) // development: parts switched off (kernels built with -D TF_LAB)
    for (Phase &ph : plan.phases)
      for (Op &op : ph.ops)
        op.i1 = (op.i1 & 15) | (std::atoi(lab) << 4);
  if (const char *dump = std::getenv("DH_TF_DUMP_OPS")) { // development: the first phase's ops as bytes
    std::ofstream f(dump, std::ios::binary);
    f.write(reinterpret_cast<const char *>(plan.phases[0].ops.data()),
            static_cast<std::streamsize>(plan.phases[0].ops.size() * sizeof(Op)));
  }
  if (!plan.phases[0].ok || !m.upload_plan(plan, nullptr))
    return -1;
  if (note)
    *note = plan.phases[0].note;
  // half a second of work first: after an idle spell the GPU's clock is low and the first numbers come out
  // 10-20 % too slow
  for (const auto start = std::chrono::steady_clock::now();
       std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < 0.5;)
    m.time_phases(plan, copies, 20);
  const double one = m.time_phases(plan, 1, reps), all = m.time_phases(plan, copies, reps);
  return (all - one) / (copies - 1);
}

// rows x n x k (k input columns) with random codes, weights and start values, scale 1 and bias 0: the GPU's
// fp32 results must be the exact integer sums
bool TfCuda::check_qgemm(int rows, int n, int k, unsigned seed, std::string *report) {
  Impl &m = *impl;
  if (m.d->cuCtxSetCurrent(m.context))
    return false;
  m.d->cuStreamSynchronize(m.stream);
  const size_t R = static_cast<size_t>(rows), N = static_cast<size_t>(n), K = static_cast<size_t>(k);
  std::vector<uint8_t> x(R * K);
  std::vector<int8_t> w(N * K);
  std::vector<int32_t> init(N);
  std::vector<float> qp(2 * N);
  uint64_t state = seed * 0x9E3779B97F4A7C15ull + 1;
  auto next = [&state] {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return static_cast<uint32_t>(state >> 16);
  };
  for (uint8_t &v : x)
    v = static_cast<uint8_t>(next());
  for (int8_t &v : w)
    v = static_cast<int8_t>(static_cast<int>(next() % 255) - 127);
  for (size_t o = 0; o < N; ++o) {
    init[o] = static_cast<int32_t>(next() % 200001) - 100000;
    qp[2 * o] = 1.0f;
    qp[2 * o + 1] = 0.0f;
  }
  DevicePtr dx = 0, dw = 0, dq = 0, di = 0, dout = 0;
  if (!m.upload_raw(dx, x.data(), x.size(), 32 * K, nullptr) || !m.upload_raw(dw, w.data(), w.size(), 32 * K, nullptr) ||
      !m.upload_raw(dq, qp.data(), qp.size() * 4, 64, nullptr) || !m.upload_raw(di, init.data(), init.size() * 4, 64, nullptr) ||
      !m.alloc_zero(dout, (R + 32) * N * 4, nullptr))
    return false;
  Gemm g = m.product(EP_F32, dx, dw, dq, dout, rows, n, k / 2);
  g.q = true;
  g.init = di;
  Plan plan;
  plan.phases.push_back(m.gemm("check", {g}));
  if (!plan.phases[0].ok || !m.upload_plan(plan, nullptr) || m.launch(plan, 1) || m.d->cuStreamSynchronize(m.stream))
    return false;
  std::vector<float> got(R * N);
  if (m.d->cuMemcpyDtoH_v2(got.data(), dout, got.size() * 4))
    return false;
  size_t wrong = 0;
  long long top = 0;
  for (size_t r = 0; r < R; ++r)
    for (size_t o = 0; o < N; ++o) {
      long long sum = init[o];
      for (size_t j = 0; j < K; ++j)
        sum += static_cast<long long>(x[r * K + j]) * w[o * K + j];
      top = std::max(top, sum < 0 ? -sum : sum);
      wrong += static_cast<float>(sum) != got[r * N + o];
    }
  if (report) {
    char text[300];
    std::snprintf(text, sizeof(text), "%d x %d x %d: %zu of %zu sums differ (largest |sum| %lld); %s", rows, n, k, wrong,
                  R * N, top, plan.phases[0].note.c_str());
    *report = text;
  }
  return wrong == 0;
}

bool TfCuda::load(const TfWeights &w, const TfCudaOptions &options, std::string *error) {
  Impl &m = *impl;
  std::string dummy;
  if (!error)
    error = &dummy;
  m.release();
  m.plans.clear();
  m.d = cuda::Driver::get(error);
  if (!m.d)
    return false;
  const cuda::Driver *d = m.d;
  cuda::Result r;
  if ((r = d->cuInit(0)))
    return m.fail(error, "cuInit", r);
  if ((r = d->cuDeviceGet(&m.device, options.device)))
    return m.fail(error, "no CUDA device " + std::to_string(options.device), r);
  char name[128] = {0};
  int major = 0, minor = 0, sms = 0;
  d->cuDeviceGetName(name, sizeof(name) - 1, m.device);
  d->cuDeviceGetAttribute(&major, cuda::ATTR_COMPUTE_CAPABILITY_MAJOR, m.device);
  d->cuDeviceGetAttribute(&minor, cuda::ATTR_COMPUTE_CAPABILITY_MINOR, m.device);
  d->cuDeviceGetAttribute(&sms, cuda::ATTR_MULTIPROCESSOR_COUNT, m.device);
  if (major < 8)
    return m.fail(error, std::string(name) + " (compute " + std::to_string(major) + "." + std::to_string(minor) +
                             ") is too old for this back end (needs compute 8.0, RTX 30 series or newer)");
  if ((r = d->cuDevicePrimaryCtxRetain(&m.context, m.device)))
    return m.fail(error, "cuDevicePrimaryCtxRetain", r);
  m.retained = true;
  if ((r = d->cuCtxSetCurrent(m.context)))
    return m.fail(error, "cuCtxSetCurrent", r);

  // kernels
  std::string file = options.ptx_file;
  if (file.empty() && std::getenv("DH_TF_PTX"))
    file = std::getenv("DH_TF_PTX");
  std::string ptx;
  if (!file.empty()) {
    std::ifstream in(file, std::ios::binary);
    if (!in)
      return m.fail(error, "cannot read " + file);
    std::stringstream buffer;
    buffer << in.rdbuf();
    ptx = buffer.str();
  } else {
#ifdef DH_TF_PTX_FILE
    ptx.assign(reinterpret_cast<const char *>(gdh_tf_ptxData), static_cast<size_t>(gdh_tf_ptxSize));
#else
    return m.fail(error, "no kernels: pass a PTX file (option ptx_file or environment DH_TF_PTX)");
#endif
  }
  char log[8192] = {0};
  int names[] = {cuda::JIT_ERROR_LOG_BUFFER, cuda::JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
  void *values[] = {log, reinterpret_cast<void *>(static_cast<size_t>(sizeof(log)))};
  if ((r = d->cuModuleLoadDataEx(&m.module, ptx.c_str(), 2, names, values)))
    return m.fail(error, std::string("kernel module: ") + log, r);
  if (!m.function(m.k_forward, "tf_forward", error))
    return false;
  int shared_limit = 0;
  d->cuDeviceGetAttribute(&shared_limit, cuda::ATTR_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, m.device);
  if (shared_limit < static_cast<int>(SHARED_BYTES))
    return m.fail(error, std::string(name) + " has too little shared memory per block for this back end");
  if ((r = d->cuFuncSetAttribute(m.k_forward, cuda::FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES, SHARED_BYTES)))
    return m.fail(error, "cuFuncSetAttribute", r);
  m.blocks = sms; // one block per SM
  if ((r = d->cuStreamCreate(&m.stream, cuda::STREAM_NON_BLOCKING)))
    return m.fail(error, "cuStreamCreate", r);

  // the net
  m.cfg = w.cfg;
  const TfConfig &c = m.cfg;
  const int D = c.dim, H = c.heads, F = c.ffw(), P = c.head_dim;
  const int HD = H > 0 ? D / H : 0, SC = c.smol_channels;
  const bool shapes_ok =
      H > 0 && D % 128 == 0 && D <= 1024 && D % H == 0 && (HD == 64 || HD == 32) && F % 64 == 0 &&
      (P == 64 || P == 48 || P == 32 || P == 16) && (c.value_head == 0 || c.value_head == 2) && c.pol_embed == 0 &&
      (SC == 0 || (SC % 8 == 0 && c.smol_hidden % 128 == 0 && c.smol_hidden <= 1024 && (H * c.smol_gen) % 128 == 0 &&
                   H * c.smol_gen <= 1024 && c.smol_gen % 64 == 0)) &&
      options.max_batch >= 1 && options.max_batch <= 512;
  if (!shapes_ok)
    return m.fail(error, "this net's sizes are not supported by the CUDA back end");
  m.max_batch = options.max_batch;
  if (c.slim && !(options.q8 && !w.q8.empty()))
    return m.fail(error, "this weights file has the big products only as int8 operands: load NAME.q8 and use them (q8)");
  // a slim file has no fp16 values of the four big products: the int8 path never reads them, so the device
  // buffers are filled with zeros (same layout as with a full file; smolgen's compress rows stay real)
  // the second norm's bias, with board mixing followed by the mixing weights [5, D] (the kernel reads them there)
  auto n2b_mix = [&](const TfLayer &s) {
    std::vector<float> v(s.n2b);
    v.insert(v.end(), s.mixw.begin(), s.mixw.end());
    return v;
  };
  const std::vector<float> zero_qkv(c.slim ? static_cast<size_t>(3 * D) * D : 0),
      zero_proj(c.slim ? static_cast<size_t>(D) * D : 0), zero_ff(c.slim ? static_cast<size_t>(F) * D : 0);
  bool ok = m.upload_f32(m.tok, w.tok, error) && m.upload_f32(m.sq, w.sq, error) &&
            m.upload_f32(m.normw, w.normw, error) && m.upload_f32(m.normb, w.normb, error);
  m.layers.assign(static_cast<size_t>(c.layers), LayerDev());
  for (int i = 0; ok && i < c.layers; ++i) {
    const TfLayer &s = w.layers[static_cast<size_t>(i)];
    LayerDev &l = m.layers[static_cast<size_t>(i)];
    ok = m.upload_f32(l.n1w, s.n1w, error) && m.upload_f32(l.n1b, s.n1b, error) &&
         m.upload_h16(l.projw, c.slim ? zero_proj : s.projw, error) && m.upload_f32(l.projb, s.projb, error) &&
         m.upload_f32(l.n2w, s.n2w, error) && m.upload_f32(l.n2b, n2b_mix(s), error) &&
         m.upload_h16(l.ff1w, c.slim ? zero_ff : s.ff1w, error) && m.upload_f32(l.ff1b, s.ff1b, error) &&
         m.upload_h16(l.ff2w, c.slim ? zero_ff : s.ff2w, error) && m.upload_f32(l.ff2b, s.ff2b, error);
    if (ok) { // q / k / v and smolgen's compress projection as one: [3 D + channels, D]
      std::vector<float> qw(c.slim ? zero_qkv : s.qkvw), qb(s.qkvb);
      if (c.smol_channels) {
        qw.insert(qw.end(), s.sm_compress.begin(), s.sm_compress.end());
        qb.resize(qb.size() + static_cast<size_t>(c.smol_channels), 0.0f);
      }
      ok = m.upload_h16(l.qkvw, qw, error) && m.upload_f32(l.qkvb, qb, error);
    }
    if (ok && c.smol_channels)
      ok = m.upload_h16(l.sm_hw, s.sm_hidden_w, error) &&
           m.upload_f32(l.sm_hb, s.sm_hidden_b, error) && m.upload_f32(l.sm_l1w, s.sm_ln1w, error) &&
           m.upload_f32(l.sm_l1b, s.sm_ln1b, error) && m.upload_h16(l.sm_gw, s.sm_gen_w, error) &&
           m.upload_f32(l.sm_gb, s.sm_gen_b, error) && m.upload_f32(l.sm_l2w, s.sm_ln2w, error) &&
           m.upload_f32(l.sm_l2b, s.sm_ln2b, error);
  }
  m.q8 = options.q8 && !w.q8.empty();
  for (int i = 0; ok && m.q8 && i < c.layers; ++i)
    for (int site = 0; ok && site < 4; ++site)
      ok = m.upload_q(m.layers[static_cast<size_t>(i)], site, w.q8[static_cast<size_t>(i) * 4 + site], error);
  m.qc = m.q8 && !w.q8c.empty();
  for (int i = 0; ok && m.qc && i < c.layers; ++i)
    ok = m.upload_q(m.layers[static_cast<size_t>(i)], 4, w.q8c[static_cast<size_t>(i)], error);
  if (ok && c.smol_channels)
    ok = m.upload_h16(m.smol_gen, w.smol_gen, error);
  if (ok) { // policy queries and keys as one projection [2 P, D]
    std::vector<float> pw(w.pqw), pb(w.pqb);
    pw.insert(pw.end(), w.pkw.begin(), w.pkw.end());
    pb.insert(pb.end(), w.pkb.begin(), w.pkb.end());
    ok = m.upload_h16(m.pqkw, pw, error) && m.upload_f32(m.pqkb, pb, error);
  }
  if (ok && c.value_head == 2)
    ok = m.upload_h16(m.v0w, w.v0w, error) && m.upload_f32(m.v0b, w.v0b, error) &&
         m.upload_h16(m.v1w, w.v1w, error) && m.upload_f32(m.v1b, w.v1b, error) &&
         m.upload_h16(m.v2w, w.v2w, error) && m.upload_f32(m.v2b, w.v2b, error);
  if (!ok)
    return false;

  // activations for the largest batch. Operands of matrix products have 16 rows to spare (read in 16s), their
  // results room for whole warps (rows rounded up to 32)
  const size_t B = static_cast<size_t>(m.max_batch), R = 32 * B, PAD = 32;
  const size_t C = static_cast<size_t>(c.smol_channels), SH = static_cast<size_t>(c.smol_hidden),
               SG = static_cast<size_t>(c.smol_gen), HG = static_cast<size_t>(H) * SG;
  m.sync_slots = static_cast<unsigned>(16 * c.layers + 64);
  ok = m.alloc_zero(m.tokens, R, error) && m.alloc_zero(m.h, R * D * 4, error) && m.alloc_zero(m.x, (R + PAD) * D * 2, error) &&
       m.alloc_zero(m.qkv, R * 3 * D * 2, error) && m.alloc_zero(m.a, (R + PAD) * D * 2, error) && m.alloc_zero(m.f, (R + PAD) * F * 2, error) &&
       m.alloc_zero(m.sc, (B + PAD) * 32 * C * 2, error) && m.alloc_zero(m.t1, (B + PAD) * SH * 4, error) &&
       m.alloc_zero(m.g1, (B + PAD) * SH * 2, error) && m.alloc_zero(m.t2, (B + PAD) * HG * 4, error) &&
       m.alloc_zero(m.g2, (B * H + PAD) * SG * 2, error) &&
       m.alloc_zero(m.bias, (B * H + PAD) * 1024 * 4, error) && m.alloc_zero(m.pqk, R * 2 * P * 2, error) &&
       m.alloc_zero(m.u, (B + PAD) * 1024 * 2, error) && m.alloc_zero(m.vw, (B + PAD) * 128 * 2, error) &&
       m.alloc_zero(m.out, B * TfConfig::OUTPUTS * 4, error) &&
       m.alloc_zero(m.zeros, std::max<size_t>(4096, static_cast<size_t>(3 * D + 64) * 4), error);
  if (ok && m.q8)
    ok = m.alloc_zero(m.xq, (R + PAD) * D, error) && m.alloc_zero(m.aq, (R + PAD) * D, error) &&
         m.alloc_zero(m.fq, (R + PAD) * F, error);
  if (!ok)
    return false;
  int l2 = 0, persisting = 0;
  d->cuDeviceGetAttribute(&l2, 38, m.device);          // CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE
  d->cuDeviceGetAttribute(&persisting, 108, m.device); // CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE
  m.l2_keep = options.l2_window ? static_cast<size_t>(std::max(0, std::min(persisting, l2 / 3))) : 0;
  if (const char *keep = std::getenv("DH_TF_L2")) // development: bytes, 0 = off
    m.l2_keep = static_cast<size_t>(std::atol(keep));
  if (m.l2_keep && d->cuCtxSetLimit(6, m.l2_keep)) // CU_LIMIT_PERSISTING_L2_CACHE_SIZE
    m.l2_keep = 0;
  if (m.l2_keep)
    m.keep_in_l2();
  // pinned host memory for the tokens and the results, mapped for the GPU if the driver can (see `mapped`)
  void *pinned[2] = {nullptr, nullptr};
  DevicePtr seen[2] = {0, 0};
  const size_t bytes[2] = {R, B * TfConfig::OUTPUTS * 4};
  bool map = !std::getenv("DH_TF_NO_MAP"); // (development switch)
  for (int i = 0; i < 2 && map; ++i)
    map = !d->cuMemHostAlloc(&pinned[i], bytes[i], cuda::MEMHOSTALLOC_DEVICEMAP) &&
          !d->cuMemHostGetDevicePointer_v2(&seen[i], pinned[i], 0) && seen[i];
  if (!map)
    for (int i = 0; i < 2; ++i) {
      if (pinned[i])
        d->cuMemFreeHost(pinned[i]);
      pinned[i] = nullptr;
      if ((r = d->cuMemAllocHost_v2(&pinned[i], bytes[i]))) {
        if (i)
          d->cuMemFreeHost(pinned[0]);
        return m.fail(error, "pinned memory", r);
      }
    }
  m.host_tokens = static_cast<unsigned char *>(pinned[0]);
  m.host_out = static_cast<float *>(pinned[1]);
  std::memset(pinned[0], 0, bytes[0]);
  std::memset(pinned[1], 0, bytes[1]);
  m.mapped = map;
  if (map) { // the plans (built later) take these addresses
    m.tokens = seen[0];
    m.out = seen[1];
  }
  char text[256];
  std::snprintf(text, sizeof(text), "%s (compute %d.%d, %d SMs), own CUDA kernels%s", name, major, minor, sms,
                m.q8 ? ", int8 products" : "");
  m.text = text;
  return true;
}
