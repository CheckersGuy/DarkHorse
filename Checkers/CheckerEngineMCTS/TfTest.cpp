// Test and benchmark tool for the transformer back ends that do not need LibTorch (TfRef.h, TfCuda.h):
//
//   TfTest ref NET.dht POSITIONS.ref [n]     the C++ reference against PyTorch's outputs (tf_reference.py)
//   TfTest gpu NET.dht POSITIONS.ref [n]     the CUDA back end against the C++ reference: every intermediate
//                                            tensor of one batch of 16, then the outputs of n positions in
//                                            batches of several sizes
//
// The kernels are read from the PTX file in the environment variable DH_TF_PTX.
// POSITIONS.ref comes from Training/scripts/tf_reference.py (tokens + PyTorch's outputs for them).
#include "TfCuda.h"
#include "TfRef.h"
#include "TfWeights.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

struct RefFile {
  int n = 0;
  std::vector<unsigned char> tokens; // n x 32
  std::vector<float> rounded, exact; // n x 1024: fp16-rounded weights / the training weights (PyTorch fp32)
};

bool read_ref(const std::string &path, RefFile &r) {
  std::ifstream in(path, std::ios::binary);
  uint32_t head[4];
  if (!in.read(reinterpret_cast<char *>(head), sizeof(head)) || head[0] != 0x52544844u || head[2] != 1024) {
    std::fprintf(stderr, "%s is not a reference file\n", path.c_str());
    return false;
  }
  r.n = static_cast<int>(head[1]);
  r.tokens.resize(static_cast<size_t>(r.n) * 32);
  r.rounded.resize(static_cast<size_t>(r.n) * 1024);
  r.exact.resize(r.rounded.size());
  in.read(reinterpret_cast<char *>(r.tokens.data()), static_cast<std::streamsize>(r.tokens.size()));
  in.read(reinterpret_cast<char *>(r.rounded.data()), static_cast<std::streamsize>(r.rounded.size() * 4));
  in.read(reinterpret_cast<char *>(r.exact.data()), static_cast<std::streamsize>(r.exact.size() * 4));
  if (!in) {
    std::fprintf(stderr, "%s is truncated\n", path.c_str());
    return false;
  }
  return true;
}

struct Difference {
  double worst = 0, mean = 0, worst_value = 0;
  int top_changes = 0; // positions whose largest policy logit is another move
};

// a vs b over n positions; the value slot is compared separately (worst_value)
Difference compare(const float *a, const float *b, int n, int value_slot) {
  Difference d;
  double sum = 0;
  for (int p = 0; p < n; ++p) {
    int top_a = -1, top_b = -1;
    for (int i = 0; i < 1024; ++i) {
      const double x = a[static_cast<size_t>(p) * 1024 + i], y = b[static_cast<size_t>(p) * 1024 + i];
      const double e = std::fabs(x - y);
      if (i == value_slot) {
        d.worst_value = std::max(d.worst_value, e);
        continue;
      }
      d.worst = std::max(d.worst, e);
      sum += e;
      if (top_a < 0 || x > a[static_cast<size_t>(p) * 1024 + top_a])
        top_a = i;
      if (top_b < 0 || y > b[static_cast<size_t>(p) * 1024 + top_b])
        top_b = i;
    }
    d.top_changes += top_a != top_b;
  }
  d.mean = sum / (static_cast<double>(n) * 1023);
  return d;
}

void print(const char *what, const Difference &d, int n) {
  std::printf("%-44s policy logits: max %.5f mean %.6f | value logit: max %.5f | top move differs in %d of %d\n",
              what, d.worst, d.mean, d.worst_value, d.top_changes, n);
}

int usage() {
  std::fprintf(stderr, "usage: TfTest ref|gpu NET.dht POSITIONS.ref [n]\n"
                       "       TfTest stress NET.dht POSITIONS.ref [n] [rounds]\n"
                       "       TfTest sweep NET.dht POSITIONS.ref [reps] [batch ...]\n"
                       "       TfTest profile NET.dht POSITIONS.ref [batch] [reps]\n"
                       "       TfTest gemm NET.dht POSITIONS.ref ROWS N K [WM WN COLS] [reps]\n");
  return 2;
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 4)
    return usage();
  const std::string mode = argv[1];
  TfWeights w;
  std::string error;
  if (!w.load(argv[2], &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  if (const char *q8 = std::getenv("DH_TF_Q8")) { // int8 operands for the four big products (export_q8.py)
    if (!w.load_q8(q8, &error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    std::printf("int8 operands from %s\n", q8);
  }
  if (mode == "q8check") { // TfTest q8check NET.dht FILE.q8.check: the reference's int8 arithmetic against PyTorch's
    std::ifstream in(argv[3], std::ios::binary);
    uint32_t head[2];
    if (w.q8.empty() || !in.read(reinterpret_cast<char *>(head), 8) || head[0] != 0x43385144u) {
      std::fprintf(stderr, "needs DH_TF_Q8 and a .q8.check file\n");
      return 1;
    }
    const int cn = static_cast<int>(head[1]);
    std::vector<unsigned char> tokens(static_cast<size_t>(cn) * 32);
    std::vector<float> ql(static_cast<size_t>(cn) * 1024), qv(static_cast<size_t>(cn)), fl(ql.size()), fv(qv.size());
    in.read(reinterpret_cast<char *>(tokens.data()), static_cast<std::streamsize>(tokens.size()));
    in.read(reinterpret_cast<char *>(ql.data()), static_cast<std::streamsize>(ql.size() * 4));
    in.read(reinterpret_cast<char *>(qv.data()), static_cast<std::streamsize>(qv.size() * 4));
    in.read(reinterpret_cast<char *>(fl.data()), static_cast<std::streamsize>(fl.size() * 4));
    in.read(reinterpret_cast<char *>(fv.data()), static_cast<std::streamsize>(fv.size() * 4));
    if (!in) {
      std::fprintf(stderr, "%s is truncated\n", argv[3]);
      return 1;
    }
    for (int p = 0; p < cn; ++p) { // the engine's layout: the value logit in the value slot
      ql[static_cast<size_t>(p) * 1024 + w.cfg.value_slot] = qv[static_cast<size_t>(p)];
      fl[static_cast<size_t>(p) * 1024 + w.cfg.value_slot] = fv[static_cast<size_t>(p)];
    }
    const int cnt = argc > 4 ? std::min(cn, std::atoi(argv[4])) : cn;
    std::vector<float> out(static_cast<size_t>(cnt) * 1024);
    tf_reference(w, tokens.data(), cnt, out.data());
    print("C++ int8 reference vs PyTorch's int8 simulation", compare(out.data(), ql.data(), cnt, w.cfg.value_slot), cnt);
    print("C++ int8 reference vs PyTorch's float net", compare(out.data(), fl.data(), cnt, w.cfg.value_slot), cnt);
    print("PyTorch's int8 simulation vs its float net", compare(ql.data(), fl.data(), cnt, w.cfg.value_slot), cnt);
    return 0;
  }
  RefFile ref;
  if (!read_ref(argv[3], ref))
    return 1;
  int n = argc > 4 ? std::atoi(argv[4]) : ref.n;
  n = std::max(1, std::min(n, ref.n));
  std::printf("net %s (%s, file in %s)\n", argv[2], w.description().c_str(), w.cfg.file_dtype ? "fp16" : "fp32");
  if (mode == "ref") {
    std::vector<float> out(static_cast<size_t>(n) * 1024);
    const auto start = std::chrono::steady_clock::now();
    tf_reference(w, ref.tokens.data(), n, out.data());
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("C++ reference (double), %d positions in %.1f s\n", n, seconds);
    print("vs PyTorch fp32, the file's (fp16) weights", compare(out.data(), ref.rounded.data(), n, w.cfg.value_slot), n);
    print("vs PyTorch fp32, the training weights", compare(out.data(), ref.exact.data(), n, w.cfg.value_slot), n);
    std::vector<float> rounded(out.size());
    std::map<std::string, double> range;
    TfRefOptions options;
    options.half_activations = true;
    options.range = &range;
    tf_reference(w, ref.tokens.data(), n, rounded.data(), options);
    print("activations in fp16 (the GPU plan) vs exact", compare(rounded.data(), out.data(), n, w.cfg.value_slot), n);
    std::printf("largest |value| per tensor:");
    for (const auto &[name, top] : range)
      std::printf(" %s %.4g", name.c_str(), top);
    std::printf("\n");
    return 0;
  }
  if (mode == "gpu") {
    TfCuda gpu;
    if (!gpu.load(w, TfCudaOptions(), &error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    std::printf("%s\n", gpu.description().c_str());
    // 1. every intermediate tensor of one batch against the reference with the same fp16 rounding points
    const int tn = std::min(n, 16);
    TfTrace want, got;
    TfRefOptions options;
    options.half_activations = true;
    options.trace = &want;
    std::vector<float> ref_out(static_cast<size_t>(tn) * 1024), gpu_out(ref_out.size());
    tf_reference(w, ref.tokens.data(), tn, ref_out.data(), options);
    if (!gpu.evaluate_traced(ref.tokens.data(), tn, gpu_out.data(), &got, &error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    const int P = w.cfg.head_dim; // the reference keeps policy queries and keys apart
    std::vector<float> &pqk = want.tensors["pqk"];
    pqk.resize(static_cast<size_t>(tn) * 32 * 2 * P);
    for (int r = 0; r < tn * 32; ++r)
      for (int e = 0; e < P; ++e) {
        pqk[(static_cast<size_t>(r) * 2) * P + e] = want.tensors["pq"][static_cast<size_t>(r) * P + e];
        pqk[(static_cast<size_t>(r) * 2 + 1) * P + e] = want.tensors["pk"][static_cast<size_t>(r) * P + e];
      }
    want.tensors["out"] = ref_out;
    std::printf("tensor by tensor, %d positions (difference to the reference / largest |value|):\n", tn);
    double worst_relative = 0;
    std::string worst_name;
    for (const auto &[name, t] : got.tensors) {
      const auto found = want.tensors.find(name);
      if (found == want.tensors.end() || found->second.size() != t.size()) {
        std::printf("  %-12s no reference tensor of this size (%zu values)\n", name.c_str(), t.size());
        continue;
      }
      if (name.back() == 'q' && name.find('.') != std::string::npos) { // 8-bit codes: how many differ, by how much
        size_t differ = 0;
        double far = 0;
        for (size_t i = 0; i < t.size(); ++i) {
          differ += t[i] != found->second[i];
          far = std::max(far, std::fabs(static_cast<double>(t[i]) - found->second[i]));
        }
        if (std::getenv("DH_TF_VERBOSE") || name[1] == '0' || far > 3)
          std::printf("  %-12s %zu of %zu codes differ (%.3f %%), by at most %.0f\n", name.c_str(), differ, t.size(),
                      100.0 * differ / t.size(), far);
        continue;
      }
      double top = 0, diff = 0;
      for (size_t i = 0; i < t.size(); ++i) {
        top = std::max(top, std::fabs(static_cast<double>(found->second[i])));
        diff = std::max(diff, std::fabs(static_cast<double>(t[i]) - found->second[i]));
      }
      if (diff / top > worst_relative) {
        worst_relative = diff / top;
        worst_name = name;
      }
      if (std::getenv("DH_TF_VERBOSE") || diff / top > 2e-3)
        std::printf("  %-12s %.3g / %.3g = %.2e\n", name.c_str(), diff, top, diff / top);
    }
    std::printf("  %zu tensors compared, largest relative difference %.2e (%s)\n", got.tensors.size(), worst_relative,
                worst_name.c_str());
    // 2. outputs of n positions in batches of several sizes against the exact reference
    std::vector<float> exact(static_cast<size_t>(n) * 1024), out(exact.size());
    tf_reference(w, ref.tokens.data(), n, exact.data());
    for (int batch : {16, 1, 5, 64, 37}) {
      if (batch > gpu.max_batch())
        continue;
      for (int at = 0; at < n; at += batch)
        if (!gpu.evaluate(&ref.tokens[static_cast<size_t>(at) * 32], std::min(batch, n - at),
                          &out[static_cast<size_t>(at) * 1024], &error)) {
          std::fprintf(stderr, "%s\n", error.c_str());
          return 1;
        }
      char what[64];
      std::snprintf(what, sizeof(what), "GPU, batches of %d, vs the exact reference", batch);
      print(what, compare(out.data(), exact.data(), n, w.cfg.value_slot), n);
    }
    const auto start = std::chrono::steady_clock::now();
    int rounds = 0;
    for (; rounds < 20; ++rounds)
      gpu.evaluate(ref.tokens.data(), std::min(16, n), out.data());
    std::printf("a batch of 16: %.3f ms\n",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / rounds);
    return 0;
  }
  if (mode == "qgemm") { // TfTest qgemm NET REF: products with int8 operands of many shapes against exact sums
    TfCuda gpu;
    TfCudaOptions options;
    options.max_batch = 64;
    if (!gpu.load(w, options, &error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    const int shapes[][3] = {{32, 8, 128},     {16, 64, 256},   {32, 1536, 512},  {96, 512, 512},   {160, 2048, 512},
                             {256, 1536, 512}, {512, 512, 512}, {512, 2048, 512}, {512, 512, 2048}, {2048, 1536, 512},
                             {2048, 2048, 512}, {2048, 512, 2048}, {1184, 1536, 512}, {64, 512, 2048}, {48, 200, 384}};
    int bad = 0;
    unsigned seed = 1;
    for (const auto &sh : shapes) {
      std::string report;
      const bool ok = gpu.check_qgemm(sh[0], sh[1], sh[2], seed++, &report);
      std::printf("%s  %s\n", ok ? "ok   " : "WRONG", report.c_str());
      bad += !ok;
    }
    return bad ? 1 : 0;
  }
  if (mode == "stress") { // TfTest stress NET REF [n] [rounds = 20]: the same positions in batches of many sizes
    TfCuda gpu;
    if (!gpu.load(w, TfCudaOptions(), &error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    const int rounds = argc > 5 ? std::atoi(argv[5]) : 20;
    std::vector<float> base(static_cast<size_t>(n) * 1024), out(base.size());
    for (int at = 0; at < n; at += 16)
      gpu.evaluate(&ref.tokens[static_cast<size_t>(at) * 32], std::min(16, n - at), &base[static_cast<size_t>(at) * 1024]);
    long long evaluations = 0, wrong = 0;
    double worst = 0;
    for (int round = 0; round < rounds; ++round)
      for (int batch : {1, 2, 3, 4, 5, 7, 8, 11, 16, 24, 32, 37, 64}) {
        if (batch > gpu.max_batch())
          continue;
        for (int at = 0; at < n; at += batch) {
          const int count = std::min(batch, n - at);
          if (!gpu.evaluate(&ref.tokens[static_cast<size_t>(at) * 32], count, &out[static_cast<size_t>(at) * 1024], &error)) {
            std::fprintf(stderr, "%s\n", error.c_str());
            return 1;
          }
          ++evaluations;
        }
        bool same = true;
        for (size_t i = 0; i < out.size(); ++i)
          if (out[i] != base[i]) {
            same = false;
            worst = std::max(worst, std::fabs(static_cast<double>(out[i]) - base[i]));
          }
        if (!same) {
          ++wrong;
          if (wrong <= 10)
            std::printf("round %d, batches of %d: outputs differ from the batch-16 outputs\n", round, batch);
        }
      }
    std::printf("%lld evaluations in batches of 1 to 64, %d rounds: %lld passes not bit-identical to the batch-16 "
                "outputs (largest difference %.6f)\n", evaluations, rounds, wrong, worst);
    return wrong != 0;
  }
  if (mode == "sweep") { // TfTest sweep NET REF [reps = 1000] [batch ...]: the back end set up for each batch size
    // (as the engine does for --batch + --headroom), whole evaluations timed (tokens in, logits out) and the
    // outputs checked against the exact reference; positions beyond the reference file repeat it
    const int reps = argc > 4 ? std::max(1, std::atoi(argv[4])) : 1000;
    std::vector<int> sizes;
    for (int i = 5; i < argc; ++i)
      sizes.push_back(std::atoi(argv[i]));
    if (sizes.empty())
      sizes = {1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512};
    bool first = true;
    for (int batch : sizes) {
      TfCuda gpu;
      TfCudaOptions options;
      options.max_batch = batch;
      if (!gpu.load(w, options, &error)) {
        std::printf("batch %d: %s\n", batch, error.c_str());
        continue;
      }
      if (first)
        std::printf("%s\n", gpu.description().c_str());
      first = false;
      std::vector<unsigned char> tokens(static_cast<size_t>(batch) * 32);
      for (int i = 0; i < batch; ++i)
        std::memcpy(&tokens[static_cast<size_t>(i) * 32], &ref.tokens[static_cast<size_t>(i % ref.n) * 32], 32);
      std::vector<float> out(static_cast<size_t>(batch) * 1024), expect(out.size());
      for (int i = 0; i < batch; ++i)
        std::memcpy(&expect[static_cast<size_t>(i) * 1024], &ref.exact[static_cast<size_t>(i % ref.n) * 1024],
                    1024 * sizeof(float));
      if (!gpu.evaluate(tokens.data(), batch, out.data(), &error)) {
        std::printf("batch %d: %s\n", batch, error.c_str());
        continue;
      }
      const Difference d = compare(out.data(), expect.data(), batch, w.cfg.value_slot);
      std::vector<double> us;
      const int warm = std::max(20, reps / 10);
      for (int i = 0; i < reps + warm; ++i) {
        const auto start = std::chrono::steady_clock::now();
        gpu.evaluate(tokens.data(), batch, out.data());
        if (i >= warm)
          us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
      }
      std::sort(us.begin(), us.end());
      const double median = us[us.size() / 2];
      std::printf("batch %4d: fastest %8.1f us, median %8.1f us, 99 %% %8.1f us | %9.0f evaluations/s, %6.2f us per "
                  "position | vs fp32: largest difference %.4f, mean %.5f, top move changed %d of %d\n",
                  batch, us[0], median, us[us.size() * 99 / 100], batch * 1e6 / median, median / batch, d.worst,
                  d.mean, d.top_changes, batch);
      std::fflush(stdout);
    }
    return 0;
  }
  if (mode == "time") { // TfTest time NET REF [batch = 16] [reps = 2000]: whole evaluations, tokens in, logits out
    TfCuda gpu;
    if (!gpu.load(w, TfCudaOptions(), &error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    const int batch = std::min(n, gpu.max_batch()), reps = argc > 5 ? std::atoi(argv[5]) : 2000;
    std::vector<float> out(static_cast<size_t>(batch) * 1024);
    std::vector<double> us;
    for (int i = 0; i < reps + 50; ++i) {
      const auto start = std::chrono::steady_clock::now();
      gpu.evaluate(ref.tokens.data(), batch, out.data());
      if (i >= 50)
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
    }
    std::sort(us.begin(), us.end());
    std::printf("batch of %d: fastest %.1f us, median %.1f us (%d evaluations)\n", batch, us[0], us[us.size() / 2], reps);
    return 0;
  }
  if (mode == "profile") { // TfTest profile NET REF [batch = 16] [reps = 200]
    TfCuda gpu;
    if (!gpu.load(w, TfCudaOptions(), &error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    const int batch = std::min(n, gpu.max_batch()), reps = argc > 5 ? std::atoi(argv[5]) : 200;
    const std::vector<TfCudaPhase> phases = gpu.profile(ref.tokens.data(), batch, reps);
    std::map<std::string, std::pair<double, int>> kinds;
    std::map<std::string, std::string> notes;
    double total = 0;
    for (const TfCudaPhase &ph : phases) {
      const size_t dot = ph.name.find('.');
      const std::string kind = ph.name[0] == 'L' && dot != std::string::npos ? ph.name.substr(dot + 1) : ph.name;
      kinds[kind].first += ph.microseconds;
      kinds[kind].second += 1;
      notes[kind] = ph.note;
      total += ph.microseconds;
      if (std::getenv("DH_TF_VERBOSE"))
        std::printf("  %-12s %7.1f us  %s\n", ph.name.c_str(), ph.microseconds, ph.note.c_str());
    }
    std::printf("%s; batch of %d, %zu phases, %.1f us in the kernel\n", gpu.description().c_str(), batch, phases.size(),
                total);
    for (const auto &[kind, sum] : kinds)
      std::printf("  %-8s %2d x %6.1f us = %7.1f us (%4.1f %%)  %s\n", kind.c_str(), sum.second, sum.first / sum.second,
                  sum.first, 100 * sum.first / total, notes[kind].c_str());
    std::vector<float> out(static_cast<size_t>(batch) * 1024);
    double best = 1e30;
    for (int i = 0; i < reps; ++i) {
      const auto start = std::chrono::steady_clock::now();
      gpu.evaluate(ref.tokens.data(), batch, out.data());
      best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
    }
    std::printf("  whole evaluation (tokens in, logits out): %.1f us\n", best);
    return 0;
  }
  // TfTest gemm NET REF rows n k [wm wn cols [reps] | scan]: one matrix product, cut as given (0 0 0 or nothing: as
  // the back end cuts it; scan: every cut)
  if (mode == "gemm") {
    TfCuda gpu;
    if (!gpu.load(w, TfCudaOptions(), &error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    if (argc < 7)
      return usage();
    const int rows = std::atoi(argv[4]), cols_n = std::atoi(argv[5]), k = std::atoi(argv[6]);
    const int reps = argc > 10 ? std::atoi(argv[10]) : 100;
    const double limit = static_cast<double>(rows) * cols_n * k / 38.2e12 * 1e6; // RTX 3060 Ti tensor rate, fp16 sums
    auto run = [&](int wm, int wn, int cols) {
      std::string note;
      const double us = gpu.bench_gemm(rows, cols_n, k, wm, wn, cols, reps, &note);
      if (us > 0)
        std::printf("  %-70s %6.1f us (%4.1f %% of the 3060 Ti's tensor rate)\n", note.c_str(), us, 100 * limit / us);
    };
    if (argc > 9) {
      run(std::atoi(argv[7]), std::atoi(argv[8]), std::atoi(argv[9]));
      return 0;
    }
    run(0, 0, 0);
    if (argc < 8 || std::string(argv[7]) != "scan") // the scan over all cuts only on request (it takes minutes)
      return 0;
    for (int wn = 1; wn <= 8; wn *= 2)
      for (int wm = 1; wm * wn <= 8; ++wm)
        for (int cols : {4, 5, 8, 10, 13, 16, 19, 25, 32, 38, 57, 76, 114, 152})
          run(wm, wn, cols);
    return 0;
  }
  return usage();
}
