#include "TfRef.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <cstdio>
#include <mutex>
#include <thread>

namespace {

using real = double;

inline real dot(const float *w, const real *x, int n) {
  real s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    s0 += static_cast<real>(w[i]) * x[i];
    s1 += static_cast<real>(w[i + 1]) * x[i + 1];
    s2 += static_cast<real>(w[i + 2]) * x[i + 2];
    s3 += static_cast<real>(w[i + 3]) * x[i + 3];
  }
  for (; i < n; ++i)
    s0 += static_cast<real>(w[i]) * x[i];
  return (s0 + s1) + (s2 + s3);
}

// y[o] = W[o, :] . x + b[o]   (W row-major [outs, ins]; b may be empty)
void linear(const std::vector<float> &W, const std::vector<float> &b, const real *x, int ins, int outs, real *y) {
  for (int o = 0; o < outs; ++o)
    y[o] = dot(&W[static_cast<size_t>(o) * ins], x, ins) + (b.empty() ? 0.0 : static_cast<real>(b[o]));
}

// the same product with int8 operands (TfQSite): codes of the input, an exact integer sum per output
void qlinear(const TfQSite &q, const real *x, real *y, real *codes = nullptr) {
  std::vector<int> code(static_cast<size_t>(q.k));
  for (int j = 0; j < q.k; ++j) {
    const real a = std::nearbyint((x[j] - static_cast<real>(q.m[static_cast<size_t>(j)])) * static_cast<real>(q.r[static_cast<size_t>(j)]));
    code[static_cast<size_t>(j)] = static_cast<int>(std::min<real>(std::max<real>(a, q.lo), q.hi));
    if (codes)
      codes[j] = code[static_cast<size_t>(j)];
  }
  for (int o = 0; o < q.n; ++o) {
    const signed char *w = &q.w[static_cast<size_t>(o) * q.k];
    long long sum = 0;
    for (int j = 0; j < q.k; ++j)
      sum += static_cast<long long>(code[static_cast<size_t>(j)]) * w[j];
    y[o] = static_cast<real>(sum) * static_cast<real>(q.oscale[static_cast<size_t>(o)]) + static_cast<real>(q.bias[static_cast<size_t>(o)]);
  }
}

void layer_norm(const real *x, const std::vector<float> &w, const std::vector<float> &b, int n, real *y) {
  real mean = 0;
  for (int i = 0; i < n; ++i)
    mean += x[i];
  mean /= n;
  real var = 0;
  for (int i = 0; i < n; ++i)
    var += (x[i] - mean) * (x[i] - mean);
  var /= n; // biased, as torch.nn.LayerNorm
  const real inv = 1.0 / std::sqrt(var + 1e-5);
  for (int i = 0; i < n; ++i)
    y[i] = (x[i] - mean) * inv * w[i] + b[i];
}

inline real gelu(real x) { return 0.5 * x * (1.0 + std::erf(x * 0.70710678118654752440)); }
inline real silu(real x) { return x / (1.0 + std::exp(-x)); }

struct Scratch {
  std::vector<real> h, x, qkv, bias, a, f, y, c, g1, g2, hn, pq, pk, u, w, score, codes, fcodes, xraw, ymix;
};

struct Run {
  const TfRefOptions &options;
  std::mutex lock;
  int n;
};

// one tensor of one position is complete: round it (fp16 plan), note its range, keep it for the trace
void done(Run &run, const std::string &layer, const char *kind, std::vector<real> &v, int position,
          bool half_tensor) {
  if (half_tensor && run.options.half_activations)
    for (real &x : v)
      x = tf_half_to_float(tf_float_to_half(static_cast<float>(x)));
  if (!run.options.trace && !run.options.range)
    return;
  real top = 0;
  if (run.options.range)
    for (real x : v)
      top = std::max(top, std::fabs(x));
  std::lock_guard<std::mutex> guard(run.lock);
  if (run.options.range) {
    double &r = (*run.options.range)[kind];
    r = std::max(r, top);
  }
  if (run.options.trace) {
    std::vector<float> &t = run.options.trace->tensors[layer + kind];
    if (t.empty())
      t.resize(v.size() * static_cast<size_t>(run.n));
    for (size_t i = 0; i < v.size(); ++i)
      t[static_cast<size_t>(position) * v.size() + i] = static_cast<float>(v[i]);
  }
}

void forward(const TfWeights &w, const unsigned char *tokens, float *out, Scratch &s, Run &run, int position) {
  const bool half = run.options.half_activations;
  const TfConfig &c = w.cfg;
  const int T = TfConfig::TOKENS, D = c.dim, H = c.heads, hd = D / H, F = c.ffw();
  const int sc = c.smol_channels, sh = c.smol_hidden, sg = c.smol_gen;
  s.h.resize(static_cast<size_t>(T) * D);
  s.x.resize(s.h.size());
  s.y.resize(s.h.size());
  s.a.resize(s.h.size());
  s.hn.resize(s.h.size());
  s.qkv.resize(static_cast<size_t>(T) * 3 * D);
  s.f.resize(static_cast<size_t>(T) * F);
  s.bias.assign(static_cast<size_t>(H) * T * T, 0.0);
  s.score.resize(T);
  for (int t = 0; t < T; ++t) {
    const int kind = tokens[t] < TfConfig::KINDS ? tokens[t] : 0;
    for (int d = 0; d < D; ++d)
      s.h[static_cast<size_t>(t) * D + d] = static_cast<real>(w.tok[static_cast<size_t>(kind) * D + d]) +
                                            static_cast<real>(w.sq[static_cast<size_t>(t) * D + d]);
  }
  done(run, "", "embed", s.h, position, false);
  std::vector<real> delta(static_cast<size_t>(D));
  for (int li = 0; li < c.layers; ++li) {
    const TfLayer &l = w.layers[static_cast<size_t>(li)];
    const std::string name = "L" + std::to_string(li) + ".";
    for (int t = 0; t < T; ++t)
      layer_norm(&s.h[static_cast<size_t>(t) * D], l.n1w, l.n1b, D, &s.x[static_cast<size_t>(t) * D]);
    // int8 products: the codes are made from the values before any rounding to fp16 (as the GPU makes them);
    // the trace gets them as tensors "xq", "attnq", "yq", "fq"
    const TfQSite *q8 = w.q8.empty() ? nullptr : &w.q8[static_cast<size_t>(li) * 4];
    std::vector<real> &codes = s.codes;
    if (q8) {
      codes.resize(static_cast<size_t>(T) * D);
      for (int t = 0; t < T; ++t)
        qlinear(q8[TF_Q_QKV], &s.x[static_cast<size_t>(t) * D], &s.qkv[static_cast<size_t>(t) * 3 * D], &codes[static_cast<size_t>(t) * D]);
      done(run, name, "xq", codes, position, false);
      if (!w.q8c.empty())
        s.xraw = s.x;
    }
    done(run, name, "x", s.x, position, true);
    if (!q8)
      for (int t = 0; t < T; ++t)
        linear(l.qkvw, l.qkvb, &s.x[static_cast<size_t>(t) * D], D, 3 * D, &s.qkv[static_cast<size_t>(t) * 3 * D]);
    done(run, name, "qkv", s.qkv, position, true);
    if (sc) { // smolgen: the attention bias from the whole position
      s.c.resize(static_cast<size_t>(T) * sc);
      s.g1.resize(static_cast<size_t>(sh));
      s.g2.resize(static_cast<size_t>(H) * sg);
      static const std::vector<float> none;
      for (int t = 0; t < T; ++t) {
        if (!w.q8c.empty()) // (x is still unrounded here when the products are int8: see below)
          qlinear(w.q8c[static_cast<size_t>(li)], &s.xraw[static_cast<size_t>(t) * D], &s.c[static_cast<size_t>(t) * sc]);
        else
          linear(l.sm_compress, none, &s.x[static_cast<size_t>(t) * D], D, sc, &s.c[static_cast<size_t>(t) * sc]);
      }
      done(run, name, "smol_c", s.c, position, true);
      std::vector<real> tmp(std::max(static_cast<size_t>(sh), static_cast<size_t>(H) * sg));
      linear(l.sm_hidden_w, l.sm_hidden_b, s.c.data(), T * sc, sh, tmp.data());
      for (int i = 0; i < sh; ++i)
        tmp[static_cast<size_t>(i)] = silu(tmp[static_cast<size_t>(i)]);
      layer_norm(tmp.data(), l.sm_ln1w, l.sm_ln1b, sh, s.g1.data());
      done(run, name, "smol_g1", s.g1, position, true);
      linear(l.sm_gen_w, l.sm_gen_b, s.g1.data(), sh, H * sg, tmp.data());
      for (int i = 0; i < H * sg; ++i)
        tmp[static_cast<size_t>(i)] = silu(tmp[static_cast<size_t>(i)]);
      layer_norm(tmp.data(), l.sm_ln2w, l.sm_ln2b, H * sg, s.g2.data());
      done(run, name, "smol_g2", s.g2, position, true);
      for (int hh = 0; hh < H; ++hh)
        linear(w.smol_gen, none, &s.g2[static_cast<size_t>(hh) * sg], sg, T * T,
               &s.bias[static_cast<size_t>(hh) * T * T]);
      done(run, name, "bias", s.bias, position, false);
    }
    const real scale = 1.0 / std::sqrt(static_cast<real>(hd));
    for (int hh = 0; hh < H; ++hh) {
      for (int i = 0; i < T; ++i) {
        const real *q = &s.qkv[static_cast<size_t>(i) * 3 * D + hh * hd];
        real top = -1e300;
        for (int j = 0; j < T; ++j) {
          const real *k = &s.qkv[static_cast<size_t>(j) * 3 * D + D + hh * hd];
          real sum = 0;
          for (int e = 0; e < hd; ++e)
            sum += q[e] * k[e];
          s.score[static_cast<size_t>(j)] = sum * scale + s.bias[(static_cast<size_t>(hh) * T + i) * T + j];
          top = std::max(top, s.score[static_cast<size_t>(j)]);
        }
        real total = 0;
        for (int j = 0; j < T; ++j) {
          s.score[static_cast<size_t>(j)] = std::exp(s.score[static_cast<size_t>(j)] - top);
          total += s.score[static_cast<size_t>(j)];
        }
        real *a = &s.a[static_cast<size_t>(i) * D + hh * hd];
        for (int e = 0; e < hd; ++e)
          a[e] = 0;
        for (int j = 0; j < T; ++j) {
          real p = s.score[static_cast<size_t>(j)] / total;
          if (half)
            p = tf_half_to_float(tf_float_to_half(static_cast<float>(p)));
          const real *v = &s.qkv[static_cast<size_t>(j) * 3 * D + 2 * D + hh * hd];
          for (int e = 0; e < hd; ++e)
            a[e] += p * v[e];
        }
      }
    }
    done(run, name, "attn", s.a, position, !q8);
    for (int t = 0; t < T; ++t) {
      if (q8)
        qlinear(q8[TF_Q_PROJ], &s.a[static_cast<size_t>(t) * D], delta.data(), &codes[static_cast<size_t>(t) * D]);
      else
        linear(l.projw, l.projb, &s.a[static_cast<size_t>(t) * D], D, D, delta.data());
      for (int d = 0; d < D; ++d)
        s.h[static_cast<size_t>(t) * D + d] += delta[static_cast<size_t>(d)];
    }
    if (q8)
      done(run, name, "attnq", codes, position, false);
    done(run, name, "hmid", s.h, position, false);
    for (int t = 0; t < T; ++t)
      layer_norm(&s.h[static_cast<size_t>(t) * D], l.n2w, l.n2b, D, &s.y[static_cast<size_t>(t) * D]);
    if (c.mix_ffn) { // board mixing: y[t] (1 + w0) + sum_d w_d y[neighbour d of t]
      std::vector<real> &m = s.ymix;
      m.assign(s.y.size(), 0.0);
      for (int t = 0; t < T; ++t)
        for (int d = 0; d < D; ++d) {
          real v = s.y[static_cast<size_t>(t) * D + d] * (1.0 + static_cast<real>(l.mixw[static_cast<size_t>(d)]));
          for (int k = 0; k < 4; ++k) {
            const int u = tf_neighbour(t, k);
            if (u >= 0)
              v += static_cast<real>(l.mixw[static_cast<size_t>(k + 1) * D + d]) * s.y[static_cast<size_t>(u) * D + d];
          }
          m[static_cast<size_t>(t) * D + d] = v;
        }
      s.y.swap(m);
    }
    done(run, name, "y", s.y, position, !q8);
    for (int t = 0; t < T; ++t) {
      real *f = &s.f[static_cast<size_t>(t) * F];
      if (q8)
        qlinear(q8[TF_Q_FF1], &s.y[static_cast<size_t>(t) * D], f, &codes[static_cast<size_t>(t) * D]);
      else
        linear(l.ff1w, l.ff1b, &s.y[static_cast<size_t>(t) * D], D, F, f);
      for (int i = 0; i < F; ++i)
        f[i] = gelu(f[i]);
    }
    if (q8)
      done(run, name, "yq", codes, position, false);
    done(run, name, "f", s.f, position, !q8);
    std::vector<real> &fcodes = s.fcodes;
    if (q8)
      fcodes.resize(static_cast<size_t>(T) * F);
    for (int t = 0; t < T; ++t) {
      if (q8)
        qlinear(q8[TF_Q_FF2], &s.f[static_cast<size_t>(t) * F], delta.data(), &fcodes[static_cast<size_t>(t) * F]);
      else
        linear(l.ff2w, l.ff2b, &s.f[static_cast<size_t>(t) * F], F, D, delta.data());
      for (int d = 0; d < D; ++d)
        s.h[static_cast<size_t>(t) * D + d] += delta[static_cast<size_t>(d)];
    }
    if (q8)
      done(run, name, "fq", fcodes, position, false);
    done(run, name, "h", s.h, position, false);
  }
  const int P = c.head_dim;
  s.pq.resize(static_cast<size_t>(T) * P);
  s.pk.resize(static_cast<size_t>(T) * P);
  for (int t = 0; t < T; ++t)
    layer_norm(&s.h[static_cast<size_t>(t) * D], w.normw, w.normb, D, &s.hn[static_cast<size_t>(t) * D]);
  done(run, "", "hn", s.hn, position, true);
  for (int t = 0; t < T; ++t) {
    linear(w.pqw, w.pqb, &s.hn[static_cast<size_t>(t) * D], D, P, &s.pq[static_cast<size_t>(t) * P]);
    linear(w.pkw, w.pkb, &s.hn[static_cast<size_t>(t) * D], D, P, &s.pk[static_cast<size_t>(t) * P]);
  }
  done(run, "", "pq", s.pq, position, true);
  done(run, "", "pk", s.pk, position, true);
  const real pscale = 1.0 / std::sqrt(static_cast<real>(P));
  for (int from = 0; from < T; ++from)
    for (int to = 0; to < T; ++to) {
      real sum = 0;
      for (int e = 0; e < P; ++e)
        sum += s.pq[static_cast<size_t>(from) * P + e] * s.pk[static_cast<size_t>(to) * P + e];
      out[from * T + to] = static_cast<float>(sum * pscale);
    }
  if (c.value_head == 2) { // flat: 32 values per token, all of them -> 128 -> 1
    s.u.resize(static_cast<size_t>(T) * 32);
    s.w.resize(128);
    for (int t = 0; t < T; ++t) {
      linear(w.v0w, w.v0b, &s.hn[static_cast<size_t>(t) * D], D, 32, &s.u[static_cast<size_t>(t) * 32]);
      for (int i = 0; i < 32; ++i)
        s.u[static_cast<size_t>(t) * 32 + i] = gelu(s.u[static_cast<size_t>(t) * 32 + i]);
    }
    done(run, "", "value_u", s.u, position, true);
    linear(w.v1w, w.v1b, s.u.data(), T * 32, 128, s.w.data());
    for (int i = 0; i < 128; ++i)
      s.w[static_cast<size_t>(i)] = gelu(s.w[static_cast<size_t>(i)]);
    done(run, "", "value_w", s.w, position, true);
    if (c.value_bins == 0) {
      real v;
      linear(w.v2w, w.v2b, s.w.data(), 128, 1, &v);
      out[c.value_slot] = static_cast<float>(v);
    } else { // categorical: softmax over the buckets, the mean win probability, its logit
      const int nb = c.value_bins;
      std::vector<real> z(static_cast<size_t>(nb));
      linear(w.v2w, w.v2b, s.w.data(), 128, nb, z.data());
      real mx = z[0];
      for (int i = 1; i < nb; ++i)
        mx = std::max(mx, z[static_cast<size_t>(i)]);
      real sum = 0, mean = 0;
      for (int i = 0; i < nb; ++i) {
        const real e = std::exp(z[static_cast<size_t>(i)] - mx);
        sum += e;
        mean += e * ((i + real(0.5)) / nb);
      }
      const real p = std::min(std::max(mean / sum, real(1e-6)), real(1 - 1e-6));
      out[c.value_slot] = static_cast<float>(std::log(p) - std::log1p(-p));
    }
  }
}

} // namespace

void tf_reference(const TfWeights &w, const unsigned char *tokens, int n, float *out, const TfRefOptions &options) {
  if (w.cfg.slim && w.q8.empty()) { // no float values of the big products: nothing to compute with (NaN = fails any check)
    std::fill(out, out + static_cast<size_t>(n) * TfConfig::OUTPUTS, std::numeric_limits<float>::quiet_NaN());
    return;
  }
  int threads = options.threads;
  Run run{options, {}, n};
  if (threads <= 0)
    threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  threads = std::min(threads, n);
  std::vector<std::thread> pool;
  for (int id = 0; id < threads; ++id)
    pool.emplace_back([&, id] {
      Scratch scratch;
      for (int i = id; i < n; i += threads)
        forward(w, tokens + static_cast<size_t>(i) * TfConfig::TOKENS, out + static_cast<size_t>(i) * TfConfig::OUTPUTS,
                scratch, run, i);
    });
  for (std::thread &t : pool)
    t.join();
}
