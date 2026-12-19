#include "PolicyNet.h"

#include "TfCuda.h"
#include "TfRef.h"
#include "TfWeights.h"

#ifdef DH_MCTS_TRT
#include "PolicyNetTrt.h"
#endif

// DH_MCTS_TORCH: built with LibTorch (the TensorRT back end needs it for its self-check). Without it the
// own back end is the only one.
#ifdef DH_MCTS_TORCH
#include <torch/cuda.h>
#include <ATen/Parallel.h>
#include <torch/script.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

// The engine's own CUDA kernels (TfCuda.h) with the weights of NAME.dht
struct OwnNet {
  TfCuda gpu;
  std::vector<unsigned char> tok;
  std::vector<float> out; // [n, 1024], kept for the returned pointer
  int max_batch = 16;
  bool value_head = false;
  bool q8 = false;

  // Loads the weights and checks the results on real positions (PolicyNetOptions::check_tokens):
  //  * against the exact CPU reference (fp32 arithmetic on the same weights): the back end's fp16 activations
  //    cost ~0.015 in the largest logit difference (mean ~0.0004); a wrong kernel is far outside that;
  //  * batches of every size against batches of 16: the cuts of the matrix products differ, every sum keeps
  //    its order, so the logits must be bit-identical. This is the check that would see a value read too early.
  // *checked: a line for the description.
  bool load(const std::string &dht, const PolicyNetOptions &o, std::string *checked, std::string *problem) {
    TfWeights weights; // needed only here: the GPU gets its own copy
    if (!(o.weights ? weights.load(o.weights, o.weights_size, dht, problem) : weights.load(dht, problem)))
      return false;
    value_head = weights.cfg.value_head != 0;
    if (weights.cfg.slim && !o.q8) {
      *problem = dht + " has the big products only as int8 operands (slim file): it needs NAME.q8 and --q8 1";
      return false;
    }
    if (o.q8) {
      if (o.weights && !o.q8_data) {
        *problem = "int8 operands (--q8): weights from memory need theirs from memory too";
        return false;
      }
      if (!(o.q8_data ? weights.load_q8(o.q8_data, o.q8_size, std::filesystem::path(dht).replace_extension(".q8").string(), problem)
                      : weights.load_q8(std::filesystem::path(dht).replace_extension(".q8").string(), problem)))
        return false;
    }
    q8 = !weights.q8.empty();
    TfCudaOptions options;
    options.max_batch = max_batch = std::max(16, o.max_batch);
    if (!gpu.load(weights, options, problem))
      return false;
    const int n = static_cast<int>(o.check_tokens.size() / PolicyNet::TOKENS);
    if (n == 0) {
      *problem = "no positions for the self-check of the own back end";
      return false;
    }
    std::vector<unsigned char> t(o.check_tokens.size());
    for (size_t i = 0; i < t.size(); ++i)
      t[i] = static_cast<unsigned char>(o.check_tokens[i]);
    const size_t OUT = PolicyNet::OUTPUTS;
    std::vector<float> got(static_cast<size_t>(n) * OUT);
    for (int start = 0; start < n; start += 16)
      if (!gpu.evaluate(&t[static_cast<size_t>(start) * PolicyNet::TOKENS], std::min(16, n - start),
                        &got[static_cast<size_t>(start) * OUT], problem))
        return false;

    const auto t0 = std::chrono::steady_clock::now();
    const int ref_n = o.check ? n : std::min(n, 8);
    std::vector<float> ref(static_cast<size_t>(ref_n) * OUT);
    TfRefOptions ref_options;
    // a few threads: the engine starts next to other engines in matches
    ref_options.threads = static_cast<int>(std::min(4u, std::max(1u, std::thread::hardware_concurrency())));
    tf_reference(weights, t.data(), ref_n, ref.data(), ref_options);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double worst = 0.0, sum = 0.0;
    bool finite = true;
    for (size_t i = 0; i < got.size(); ++i)
      finite = finite && std::isfinite(got[i]);
    for (size_t i = 0; i < ref.size(); ++i) {
      const double d = std::fabs(static_cast<double>(got[i]) - ref[i]);
      worst = std::max(worst, d);
      sum += d;
    }
    const double mean = sum / static_cast<double>(ref.size());
    char buffer[240];
    std::snprintf(buffer, sizeof(buffer), "largest logit difference to the CPU reference %.4f, mean %.5f (%d positions, %.2f s)",
                  worst, mean, ref_n, seconds);
    *checked = buffer;
    // int8 products: the reference computes the same int8 arithmetic, but a code that rounds the other way is
    // a whole step, and such flips spread (two exact runs in fp32 and fp64 differ by ~0.25 / ~0.01 as well);
    // so the limits are wider, and the products themselves are checked exactly on random data
    if (!finite || worst > (q8 ? 2.0 : 0.5) || mean > (q8 ? 0.04 : 0.02)) {
      *problem = "self-check of the own CUDA back end FAILED: " + *checked;
      return false;
    }
    if (q8) {
      const int shapes[][3] = {{96, 512, 512}, {64, 512, 2048}, {32, 1536, 512}, {512, 64, 512}};
      for (const auto &s : shapes) {
        std::string report;
        if (!gpu.check_qgemm(s[0], s[1], s[2], 7, &report)) {
          *problem = "self-check of the own CUDA back end FAILED: int8 product " + report;
          return false;
        }
      }
      *checked += ", int8 products exact";
    }

    const int top = std::min(max_batch, n);
    int different = 0, passes = 0;
    std::vector<float> part(static_cast<size_t>(top) * OUT);
    for (int round = 0; round < 2; ++round)
      for (int k = 0; k < top; ++k) {
        const int m = 1 + (k * 7 + round * 3) % top;
        const int start = (k * 13 + round * 5) % (n - m + 1);
        if (!gpu.evaluate(&t[static_cast<size_t>(start) * PolicyNet::TOKENS], m, part.data(), problem))
          return false;
        different += std::memcmp(part.data(), &got[static_cast<size_t>(start) * OUT], static_cast<size_t>(m) * OUT * 4) != 0;
        ++passes;
      }
    if (different) {
      *problem = "self-check of the own CUDA back end FAILED: " + std::to_string(different) + " of " +
                 std::to_string(passes) + " batches of other sizes differ from the batches of 16";
      return false;
    }
    *checked += ", batches of 1 to " + std::to_string(top) + " identical";
    return true;
  }

  const float *evaluate(const int64_t *tokens, int n) {
    const size_t count = static_cast<size_t>(n) * PolicyNet::TOKENS;
    tok.resize(count);
    out.resize(static_cast<size_t>(n) * PolicyNet::OUTPUTS);
    for (size_t i = 0; i < count; ++i)
      tok[i] = static_cast<unsigned char>(tokens[i]);
    std::string error;
    for (int start = 0; start < n; start += max_batch)
      if (!gpu.evaluate(&tok[static_cast<size_t>(start) * PolicyNet::TOKENS], std::min(max_batch, n - start),
                        &out[static_cast<size_t>(start) * PolicyNet::OUTPUTS], &error))
        throw std::runtime_error("policy net, own CUDA back end: " + error);
    return out.data();
  }
};

#ifdef DH_MCTS_TORCH
// LibTorch back end
struct TorchNet {
  torch::jit::Module module;
  torch::Device device{torch::kCPU};
  torch::Tensor out; // [n, 1024] float32 on the CPU (kept alive for the returned pointer)

  void load(const std::string &file, bool gpu, const std::string &precision) {
    device = torch::Device(gpu ? torch::kCUDA : torch::kCPU);
    module = torch::jit::load(file, torch::kCPU);
    module.eval();
    module.to(device);
    if (precision == "bf16")
      module.to(torch::kBFloat16);
    else if (precision == "fp16")
      module.to(torch::kHalf);
  }

  const float *evaluate(const int64_t *tokens, int n) {
    torch::NoGradGuard no_grad;
    // from_blob does not copy; .to(device) does (the tokens may change after this call returns)
    torch::Tensor t = torch::from_blob(const_cast<int64_t *>(tokens), {n, PolicyNet::TOKENS}, torch::kInt64);
    if (device.is_cuda())
      t = t.to(device);
    out = module.forward({t}).toTensor().to(torch::kCPU, torch::kFloat32).contiguous();
    return out.data_ptr<float>();
  }
};
#endif

// NAME.pt, NAME.onnx and NAME.dht for any of them (links resolved: default.pt -> NAME.pt finds the others)
void net_files(const std::string &file, std::string *pt, std::string *onnx, std::string *dht) {
  std::error_code ec;
  std::filesystem::path p = std::filesystem::canonical(file, ec);
  if (ec)
    p = file;
  *pt = std::filesystem::path(p).replace_extension(".pt").string();
  *onnx = std::filesystem::path(p).replace_extension(".onnx").string();
  *dht = std::filesystem::path(p).replace_extension(".dht").string();
}

} // namespace

struct PolicyNet::Impl {
  std::unique_ptr<OwnNet> own;
#ifdef DH_MCTS_TORCH
  std::unique_ptr<TorchNet> torch;
#endif
#ifdef DH_MCTS_TRT
  std::unique_ptr<TrtNet> trt;
#endif
  std::string text;
  bool ok = false;
  bool value_head = false;
  int max_batch = 16;

  bool trt_loaded() const {
#ifdef DH_MCTS_TRT
    return trt != nullptr;
#else
    return false;
#endif
  }
};

PolicyNet::PolicyNet() : impl(std::make_unique<Impl>()) {}
PolicyNet::~PolicyNet() = default;

bool PolicyNet::loaded() const { return impl->ok; }
bool PolicyNet::has_value_head() const { return impl->value_head; }
int PolicyNet::max_batch() const { return impl->max_batch; }
std::string PolicyNet::description() const { return impl->text; }

bool PolicyNet::load(const PolicyNetOptions &o, std::string *error) {
  std::string dummy;
  if (!error)
    error = &dummy;
  try {
#ifdef DH_MCTS_TORCH
    // one CPU thread: the engine runs next to other engines in matches (GPU inference needs no more)
    at::set_num_threads(1);
    // no profiling executor: it specialises the graph on the first batch shapes and re-optimises when
    // the batch size changes (latency spikes inside a 100 ms search)
    torch::jit::setGraphExecutorOptimize(false);

    const bool have_gpu = torch::cuda::is_available();
#else
    const bool have_gpu = true; // the own back end finds out
    if (o.device == "cpu" || o.backend == "torch" || o.backend == "trt") {
      *error = "this engine was built without LibTorch: only the own CUDA back end (GPU, --backend auto or own)";
      return false;
    }
#endif
    const bool want_gpu = o.device == "cuda" || (o.device == "auto" && have_gpu);
    if (o.device != "auto" && o.device != "cuda" && o.device != "cpu") {
      *error = "unknown device '" + o.device + "' (auto, cuda, cpu)";
      return false;
    }
    if (o.device == "cuda" && !have_gpu) {
      *error = "no CUDA device available (--device cpu runs on the CPU)";
      return false;
    }
    if (o.precision != "auto" && o.precision != "bf16" && o.precision != "fp16" && o.precision != "fp32") {
      *error = "unknown precision '" + o.precision + "' (auto, bf16, fp16, fp32)";
      return false;
    }
    if (o.backend != "auto" && o.backend != "torch" && o.backend != "trt" && o.backend != "own") {
      *error = "unknown back end '" + o.backend + "' (auto, torch, trt, own)";
      return false;
    }
    std::string pt, onnx, dht;
    net_files(o.file, &pt, &onnx, &dht);
    if (o.weights)
      dht = o.file; // weights from memory: the name as it is
    const bool have_pt = std::filesystem::exists(pt), have_onnx = std::filesystem::exists(onnx),
               have_dht = o.weights != nullptr || std::filesystem::exists(dht);
    impl->value_head = std::filesystem::exists(std::filesystem::path(pt).replace_extension(".value"));

    bool use_trt = false;
    std::string why_not;
#ifdef DH_MCTS_TRT
    if (!want_gpu)
      why_not = "TensorRT needs a GPU";
    else if (!have_onnx)
      why_not = "no ONNX file " + onnx + " (export_transformer.py writes it next to the .pt file)";
    else if (!have_pt)
      why_not = "TensorRT needs the TorchScript file " + pt + " as well (for its self-check)";
    else if (o.precision != "auto")
      why_not = "TensorRT runs in the precision of its ONNX file (no --precision)";
    else
      use_trt = o.backend == "auto" || o.backend == "trt";
#else
    why_not = "this engine was built without TensorRT";
#endif
    if (o.backend == "trt" && !use_trt) {
      *error = why_not;
      return false;
    }

#ifdef DH_MCTS_TRT
    if (use_trt) {
      auto trt = std::make_unique<TrtNet>();
      bool built = false;
      std::string problem;
      bool good = trt->load(onnx, &built, &problem);
      std::string checked;
      if (good && (built || o.check)) {
        // The plan against LibTorch in fp32 on real positions, in batches of every size class. A correct
        // fp16 plan differs by ~0.1-0.4 in the largest logit difference; the miscompiled ones by > 10.
        const int n = static_cast<int>(o.check_tokens.size() / TOKENS);
        if (n == 0) {
          good = false;
          problem = "no positions for the TensorRT self-check";
        } else {
          TorchNet ref;
          ref.load(pt, true, "fp32");
          const int sizes[] = {1, 8, 3, 16, 13, 32, 24, 64, 48};
          double worst = 0.0, sum = 0.0;
          bool finite = true;
          int done = 0;
          for (int round = 0; done < n; ++round) {
            const int m = std::min(sizes[round % 9], n - done);
            const int64_t *tok = &o.check_tokens[static_cast<size_t>(done) * TOKENS];
            const float *a = trt->evaluate(tok, m);
            const float *b = ref.evaluate(tok, m);
            for (int i = 0; i < m * OUTPUTS; ++i) {
              const double d = std::fabs(static_cast<double>(a[i]) - b[i]);
              finite = finite && std::isfinite(a[i]);
              worst = std::max(worst, d);
              sum += d;
            }
            done += m;
          }
          const double mean = sum / (static_cast<double>(n) * OUTPUTS);
          char buffer[200];
          std::snprintf(buffer, sizeof(buffer), "largest logit difference to LibTorch fp32 %.3f, mean %.4f (%d positions)",
                        worst, mean, n);
          checked = buffer;
          if (!finite || worst > 2.0 || mean > 0.1) {
            good = false;
            problem = "TensorRT self-check FAILED, the plan is not used: " + checked;
          }
        }
      }
      if (good && built && !trt->save_plan(&problem))
        std::cerr << "warning: " << problem << " (the plan will be built again next time)" << std::endl;
      std::string graphs = "no CUDA graphs";
      if (good && o.cuda_graphs) {
        // every batch size the search uses, in a mixed order, with and without its graph: must be identical
        const int n = static_cast<int>(o.check_tokens.size() / TOKENS);
        const int top = std::min({std::max(1, o.max_batch), TrtNet::MAX_BATCH, n});
        float worst = 0.0f;
        for (int round = 0; round < 2; ++round)
          for (int k = 0; k < top; ++k) {
            const int m = 1 + (k * 7 + round * 3) % top; // a permutation of 1..top when top is not a multiple of 7
            const int start = (k * 13) % (n - m + 1);
            worst = std::max(worst, trt->graph_difference(&o.check_tokens[static_cast<size_t>(start) * TOKENS], m));
            worst = std::max(worst, trt->graph_difference(&o.check_tokens[static_cast<size_t>(start) * TOKENS], 1 + k % top));
          }
        if (worst == 0.0f) {
          trt->set_cuda_graphs(true);
          graphs = "CUDA graphs (identical to normal calls)";
        } else {
          trt->set_cuda_graphs(false);
          std::cerr << "warning: CUDA graphs give different logits (largest difference " << worst
                    << "); normal calls" << std::endl;
        }
      } else if (good) {
        trt->set_cuda_graphs(false);
      }
      if (good) {
        impl->trt = std::move(trt);
        impl->text = onnx + ", " + impl->trt->description() + ", cuda, fp16, " + graphs +
                     (checked.empty() ? "" : "; " + checked);
      } else if (o.backend == "trt") {
        *error = problem;
        return false;
      } else {
        std::cerr << "warning: " << problem << "; not using TensorRT" << std::endl;
      }
    }
#endif
    if (!impl->trt_loaded() && (o.backend == "auto" || o.backend == "own")) {
      std::string problem;
      bool tried = false;
      if (!want_gpu)
        problem = "the own CUDA back end needs a GPU";
      else if (!have_dht)
        problem = "no weights file " + dht + " (export_transformer.py writes it next to the .pt file)";
      else if (o.precision != "auto")
        problem = "the own CUDA back end has one precision (fp16 activations, fp32 sums; no --precision)";
      else {
        tried = true;
        auto own = std::make_unique<OwnNet>();
        std::string checked;
        if (own->load(dht, o, &checked, &problem)) {
          impl->text = dht + ", " + own->gpu.description() + (own->q8 ? ", cuda, int8 + fp16; " : ", cuda, fp16; ") + checked;
          impl->value_head = own->value_head;
          impl->own = std::move(own);
        }
      }
      if (!impl->own) {
#ifdef DH_MCTS_TORCH
        if (o.backend == "own") {
          *error = problem;
          return false;
        }
        if (tried)
          std::cerr << "warning: " << problem << "; using LibTorch" << std::endl;
#else
        (void)tried;
        *error = problem;
        return false;
#endif
      }
    }
#ifdef DH_MCTS_TORCH
    if (!impl->trt_loaded() && !impl->own) {
      if (!have_pt) {
        *error = "no TorchScript file " + pt;
        return false;
      }
      const std::string prec = o.precision == "auto" ? (want_gpu ? "bf16" : "fp32") : o.precision;
      impl->torch = std::make_unique<TorchNet>();
      impl->torch->load(pt, want_gpu, prec);
      impl->text = pt + ", LibTorch, " + (want_gpu ? "cuda" : "cpu") + ", " + prec;
    }
#else
    (void)have_pt;
    (void)have_onnx;
#endif
    impl->ok = true;
    impl->max_batch = std::max(1, o.max_batch);
    // warm-up: CUDA context, library handles, and one call per batch size (the first call of a new
    // batch size is slow; a 10 ms search must not pay that)
    const int top = std::max(1, o.max_batch);
    std::vector<int64_t> tok(static_cast<size_t>(top) * TOKENS, 0);
    for (int round = 0; round < 2; ++round)
      for (int n = 1; n <= top; ++n)
        evaluate(tok.data(), n);
    return true;
  } catch (const std::exception &e) {
    impl->ok = false;
    *error = e.what();
    return false;
  }
}

const float *PolicyNet::evaluate(const int64_t *tokens, int n) {
#ifdef DH_MCTS_TRT
  if (impl->trt)
    return impl->trt->evaluate(tokens, n);
#endif
#ifdef DH_MCTS_TORCH
  if (impl->torch)
    return impl->torch->evaluate(tokens, n);
#endif
  return impl->own->evaluate(tokens, n);
}
