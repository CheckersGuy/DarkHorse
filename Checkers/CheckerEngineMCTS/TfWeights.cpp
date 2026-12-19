#include "TfWeights.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>

float tf_half_to_float(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, bits;
  if (exp == 0) {
    if (man == 0) {
      bits = sign;
    } else { // subnormal: normalise
      int e = -1;
      do {
        ++e;
        man <<= 1;
      } while (!(man & 0x400u));
      bits = sign | static_cast<uint32_t>(127 - 15 - e) << 23 | (man & 0x3FFu) << 13;
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | man << 13;
  } else {
    bits = sign | (exp + 127 - 15) << 23 | man << 13;
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

uint16_t tf_float_to_half(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
  const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t man = x & 0x7FFFFFu;
  if (((x >> 23) & 0xFFu) == 0xFFu) // inf / nan
    return static_cast<uint16_t>(sign | 0x7C00u | (man ? 0x200u : 0u));
  if (exp >= 31)
    return static_cast<uint16_t>(sign | 0x7C00u); // overflow -> inf
  if (exp <= 0) {
    if (exp < -10)
      return sign; // underflow -> 0
    man |= 0x800000u;
    const int shift = 14 - exp; // 14..24
    uint32_t half = man >> shift;
    const uint32_t rest = man & ((1u << shift) - 1), mid = 1u << (shift - 1);
    if (rest > mid || (rest == mid && (half & 1u)))
      ++half;
    return static_cast<uint16_t>(sign | half);
  }
  uint32_t half = static_cast<uint32_t>(exp) << 10 | man >> 13;
  const uint32_t rest = man & 0x1FFFu;
  if (rest > 0x1000u || (rest == 0x1000u && (half & 1u)))
    ++half; // may carry into the exponent (and to inf): still the right value
  return static_cast<uint16_t>(sign | half);
}

int tf_neighbour(int t, int d) {
  const int r = t / 4, c = 2 * (t % 4) + (r % 2 == 0 ? 1 : 0);
  const int nr = r + (d < 2 ? -1 : 1), nc = c + ((d & 1) ? 1 : -1);
  return nr < 0 || nr > 7 || nc < 0 || nc > 7 ? -1 : nr * 4 + nc / 2;
}

namespace {

uint64_t checksum(const unsigned char *data, size_t length) {
  uint64_t sum = 0;
  size_t i = 0, word = 0;
  for (; i + 4 <= length; i += 4, ++word) {
    uint32_t w;
    std::memcpy(&w, &data[i], 4);
    sum += static_cast<uint64_t>(w) * (2 * word + 1);
  }
  if (i < length) {
    uint32_t w = 0;
    std::memcpy(&w, &data[i], length - i);
    sum += static_cast<uint64_t>(w) * (2 * word + 1);
  }
  return sum;
}

} // namespace

bool TfWeights::load_q8(const std::string &path, std::string *error) {
  std::string dummy;
  if (!error)
    error = &dummy;
  q8.clear();
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    *error = "cannot open " + path;
    return false;
  }
  const std::streamoff size = in.tellg();
  std::vector<unsigned char> data(static_cast<size_t>(std::max<std::streamoff>(size, 0)));
  in.seekg(0);
  in.read(reinterpret_cast<char *>(data.data()), size);
  if (!in) {
    *error = "cannot read " + path;
    return false;
  }
  return load_q8(data.data(), data.size(), path, error);
}

bool TfWeights::load_q8(const unsigned char *data, size_t size, const std::string &path, std::string *error) {
  std::string dummy;
  if (!error)
    error = &dummy;
  q8.clear();
  uint32_t head[8];
  if (!data || size < sizeof(head) + 8) {
    *error = "cannot read " + path + " (too short)";
    return false;
  }
  std::memcpy(head, data, sizeof(head));
  if (head[0] != 0x38514844u || head[1] != 1 || head[5] != 4) {
    *error = path + " is not an int8 operand file of this engine (magic / version)";
    return false;
  }
  if (static_cast<int>(head[2]) != cfg.layers || static_cast<int>(head[3]) != cfg.dim || static_cast<int>(head[4]) != cfg.ff) {
    *error = path + " belongs to a net of another size";
    return false;
  }
  const size_t end = size - 8, d = static_cast<size_t>(cfg.dim), f = static_cast<size_t>(cfg.ffw());
  const size_t ks[4] = {d, d, d, f}, ns[4] = {3 * d, d, f, d};
  size_t pos = sizeof(head);
  std::vector<TfQSite> sites(static_cast<size_t>(cfg.layers) * 4);
  for (size_t i = 0; i < sites.size(); ++i) {
    TfQSite &s = sites[i];
    uint32_t kn[2];
    int32_t range[2];
    if (pos + 16 > end) {
      *error = path + ": the file is too short";
      return false;
    }
    std::memcpy(kn, &data[pos], 8);
    std::memcpy(range, &data[pos + 8], 8);
    pos += 16;
    s.k = static_cast<int>(kn[0]);
    s.n = static_cast<int>(kn[1]);
    s.lo = range[0];
    s.hi = range[1];
    const size_t k = ks[i % 4], n = ns[i % 4];
    if (kn[0] != k || kn[1] != n || !((s.lo == -127 && s.hi == 127) || (s.lo == 0 && s.hi == 255)) ||
        pos + (2 * k + 2 * n) * 4 + n * k > end) {
      *error = path + ": unexpected sizes or code range of a product";
      return false;
    }
    auto take = [&](std::vector<float> &v, size_t count) {
      v.resize(count);
      std::memcpy(v.data(), &data[pos], count * 4);
      pos += count * 4;
    };
    take(s.m, k);
    take(s.r, k);
    take(s.oscale, n);
    take(s.bias, n);
    s.w.resize(n * k);
    std::memcpy(s.w.data(), &data[pos], n * k);
    pos += n * k;
  }
  uint64_t stored;
  std::memcpy(&stored, &data[end], 8);
  if (pos != end || stored != checksum(data, end)) {
    *error = path + ": size or checksum mismatch (damaged file)";
    return false;
  }
  q8 = std::move(sites);
  q8_file = path;
  q8c.clear();
  if (cfg.smol_channels && !std::getenv("DH_TF_Q8_FLOAT_SMOLGEN")) {
    const size_t C = static_cast<size_t>(cfg.smol_channels);
    q8c.resize(static_cast<size_t>(cfg.layers));
    for (size_t li = 0; li < q8c.size(); ++li) {
      const TfQSite &in = q8[li * 4 + TF_Q_QKV]; // the codes: (x - m) r
      const std::vector<float> &w = layers[li].sm_compress;
      TfQSite &s = q8c[li];
      s.k = in.k;
      s.n = static_cast<int>(C);
      s.lo = in.lo;
      s.hi = in.hi;
      s.m = in.m;
      s.r = in.r;
      s.oscale.resize(C);
      s.bias.resize(C);
      s.w.resize(C * d);
      for (size_t o = 0; o < C; ++o) { // W x = sum_j (W[j] / r[j]) code[j] + W . m
        double top = 1e-30, offset = 0;
        for (size_t j = 0; j < d; ++j) {
          top = std::max(top, std::fabs(static_cast<double>(w[o * d + j]) / in.r[j]));
          offset += static_cast<double>(w[o * d + j]) * in.m[j];
        }
        const double step = top / 127;
        for (size_t j = 0; j < d; ++j) {
          const double v = std::nearbyint(static_cast<double>(w[o * d + j]) / in.r[j] / step);
          s.w[o * d + j] = static_cast<signed char>(std::max(-127.0, std::min(127.0, v)));
        }
        s.oscale[o] = static_cast<float>(step);
        s.bias[o] = static_cast<float>(offset);
      }
    }
  }
  return true;
}

size_t TfWeights::count() const {
  size_t n = tok.size() + sq.size() + smol_gen.size() + normw.size() + normb.size() + pqw.size() + pqb.size() +
             pkw.size() + pkb.size() + v0w.size() + v0b.size() + v1w.size() + v1b.size() + v2w.size() + v2b.size();
  for (const TfLayer &l : layers)
    n += l.n1w.size() + l.n1b.size() + l.qkvw.size() + l.qkvb.size() + l.projw.size() + l.projb.size() +
         l.n2w.size() + l.n2b.size() + l.mixw.size() + l.ff1w.size() + l.ff1b.size() + l.ff2w.size() + l.ff2b.size() +
         l.sm_compress.size() + l.sm_hidden_w.size() + l.sm_hidden_b.size() + l.sm_ln1w.size() + l.sm_ln1b.size() +
         l.sm_gen_w.size() + l.sm_gen_b.size() + l.sm_ln2w.size() + l.sm_ln2b.size();
  if (cfg.slim) // the big products' weights are the int8 operands
    for (const TfQSite &s : q8)
      n += s.w.size();
  return n;
}

std::string TfWeights::description() const {
  char buffer[200];
  std::snprintf(buffer, sizeof(buffer), "%d x %d, %d heads%s%s%s, %.1fM weights", cfg.layers, cfg.dim, cfg.heads,
                cfg.smol_channels ? ", smolgen" : "", cfg.mix_ffn ? ", board mixing" : "",
                cfg.value_head ? (cfg.value_bins ? ", categorical value head" : ", value head") : "", count() / 1e6);
  return buffer;
}

bool TfWeights::load(const std::string &path, std::string *error) {
  std::string dummy;
  if (!error)
    error = &dummy;
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    *error = "cannot open " + path;
    return false;
  }
  const std::streamoff size = in.tellg();
  std::vector<unsigned char> data(static_cast<size_t>(std::max<std::streamoff>(size, 0)));
  in.seekg(0);
  in.read(reinterpret_cast<char *>(data.data()), size);
  if (!in) {
    *error = "cannot read " + path;
    return false;
  }
  return load(data.data(), data.size(), path, error);
}

bool TfWeights::load(const unsigned char *data, size_t size, const std::string &path, std::string *error) {
  std::string dummy;
  if (!error)
    error = &dummy;
  if (size < 64 + 8) {
    *error = path + " is too short for a weights file";
    return false;
  }
  uint32_t head[16];
  std::memcpy(head, data, sizeof(head));
  if (head[0] != 0x46544844u || (head[1] != 1 && head[1] != 1 + 256)) {
    *error = path + " is not a weights file of this engine (magic / version)";
    return false;
  }
  cfg.layers = static_cast<int>(head[2]);
  cfg.dim = static_cast<int>(head[3]);
  cfg.heads = static_cast<int>(head[4]);
  cfg.ff = static_cast<int>(head[5]);
  cfg.head_dim = static_cast<int>(head[6]);
  cfg.smol_channels = static_cast<int>(head[7]);
  cfg.smol_hidden = static_cast<int>(head[8]);
  cfg.smol_gen = static_cast<int>(head[9]);
  cfg.value_head = static_cast<int>(head[10] & 0xffu);
  cfg.value_bins = static_cast<int>(head[10] >> 8); // export_transformer.py: value head + 256 x buckets
  cfg.pol_embed = static_cast<int>(head[11]);
  cfg.mix_ffn = head[1] == 1 + 256;
  cfg.file_dtype = static_cast<int>(head[12] & 0xffu);
  cfg.slim = (head[12] >> 8) == 1;
  cfg.value_slot = static_cast<int>(head[13]);
  const bool sane = cfg.layers >= 1 && cfg.layers <= 64 && cfg.dim >= 32 && cfg.dim <= 4096 && cfg.heads >= 1 &&
                    cfg.dim % cfg.heads == 0 && cfg.ff >= 1 && (cfg.ff <= 16 || (cfg.ff % 64 == 0 && cfg.ff <= 16384)) && cfg.head_dim >= 1 &&
                    cfg.head_dim <= 1024 && cfg.smol_channels >= 0 && cfg.smol_channels <= 256 &&
                    cfg.smol_hidden <= 4096 && cfg.smol_gen <= 4096 && cfg.file_dtype <= 1 && (head[12] >> 8) <= 1 && cfg.value_slot >= 0 &&
                    cfg.value_slot < TfConfig::OUTPUTS && head[14] == 32 && head[15] == 5 &&
                    (cfg.value_bins == 0 || (cfg.value_head == 2 && cfg.value_bins >= 2 && cfg.value_bins <= 128));
  if (!sane) {
    *error = path + ": unexpected net sizes in the header";
    return false;
  }
  if (cfg.pol_embed != 0 || cfg.value_head == 1) {
    *error = path + ": a policy embedding or a mean value head is not supported by this back end";
    return false;
  }
  const size_t width = cfg.file_dtype == 1 ? 2 : 4;
  size_t pos = sizeof(head);
  const size_t end = size - 8;
  bool short_file = false;
  auto take = [&](std::vector<float> &v, size_t n) {
    if (short_file || pos + n * width > end) {
      short_file = true;
      return;
    }
    v.resize(n);
    if (width == 4) {
      std::memcpy(v.data(), &data[pos], n * 4);
    } else {
      for (size_t i = 0; i < n; ++i) {
        uint16_t h;
        std::memcpy(&h, &data[pos + 2 * i], 2);
        v[i] = tf_half_to_float(h);
      }
    }
    pos += n * width;
  };
  const size_t d = static_cast<size_t>(cfg.dim), f = static_cast<size_t>(cfg.ffw());
  const size_t sc = static_cast<size_t>(cfg.smol_channels), sh = static_cast<size_t>(cfg.smol_hidden),
               sg = static_cast<size_t>(cfg.smol_gen), hg = static_cast<size_t>(cfg.heads) * sg;
  take(tok, TfConfig::KINDS * d);
  take(sq, TfConfig::TOKENS * d);
  layers.assign(static_cast<size_t>(cfg.layers), TfLayer());
  for (TfLayer &l : layers) {
    take(l.n1w, d);
    take(l.n1b, d);
    if (!cfg.slim) // a slim file has the four big products only as int8 operands (NAME.q8)
      take(l.qkvw, 3 * d * d);
    take(l.qkvb, 3 * d);
    if (!cfg.slim)
      take(l.projw, d * d);
    take(l.projb, d);
    take(l.n2w, d);
    take(l.n2b, d);
    if (cfg.mix_ffn)
      take(l.mixw, 5 * d);
    if (!cfg.slim)
      take(l.ff1w, f * d);
    take(l.ff1b, f);
    if (!cfg.slim)
      take(l.ff2w, d * f);
    take(l.ff2b, d);
    if (sc) {
      take(l.sm_compress, sc * d);
      take(l.sm_hidden_w, sh * TfConfig::TOKENS * sc);
      take(l.sm_hidden_b, sh);
      take(l.sm_ln1w, sh);
      take(l.sm_ln1b, sh);
      take(l.sm_gen_w, hg * sh);
      take(l.sm_gen_b, hg);
      take(l.sm_ln2w, hg);
      take(l.sm_ln2b, hg);
    }
  }
  if (sc)
    take(smol_gen, static_cast<size_t>(TfConfig::TOKENS) * TfConfig::TOKENS * sg);
  take(normw, d);
  take(normb, d);
  const size_t hd = static_cast<size_t>(cfg.head_dim);
  take(pqw, hd * d);
  take(pqb, hd);
  take(pkw, hd * d);
  take(pkb, hd);
  if (cfg.value_head == 2) {
    take(v0w, 32 * d);
    take(v0b, 32);
    take(v1w, 128 * 32 * TfConfig::TOKENS);
    take(v1b, 128);
    const size_t nb = cfg.value_bins ? static_cast<size_t>(cfg.value_bins) : 1;
    take(v2w, nb * 128);
    take(v2b, nb);
  }
  if (short_file || pos != end) {
    *error = path + ": the file size does not match the net sizes in its header";
    return false;
  }
  uint64_t stored;
  std::memcpy(&stored, &data[end], 8);
  if (stored != checksum(data, end)) {
    *error = path + ": checksum mismatch (damaged file)";
    return false;
  }
  file = path;
  return true;
}
