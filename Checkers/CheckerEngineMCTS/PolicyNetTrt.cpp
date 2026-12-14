#include "PolicyNetTrt.h"

#include "PolicyNet.h"

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

namespace {

using namespace nvinfer1;

// One optimisation profile per range of batch sizes {smallest, tuned for, largest}: TensorRT picks its
// kernels for the "tuned for" size (16 x 512 net, RTX 3060 Ti: batch 8 takes 1.29 ms with its own profile,
// 1.57 ms in a profile tuned for 16). Each profile gets its own execution context.
constexpr int RANGES[][3] = {{1, 8, 8}, {9, 16, 16}, {17, 32, 32}, {33, 64, TrtNet::MAX_BATCH}};
constexpr int NUM_RANGES = sizeof(RANGES) / sizeof(RANGES[0]);

class Logger : public ILogger {
public:
  bool warnings = std::getenv("DH_TRT_VERBOSE") != nullptr;
  void log(Severity severity, const char *msg) noexcept override {
    if (severity <= Severity::kERROR || (warnings && severity == Severity::kWARNING))
      std::fprintf(stderr, "TensorRT: %s\n", msg);
  }
};

bool check(cudaError_t e, const char *what, std::string *error) {
  if (e == cudaSuccess)
    return true;
  if (error)
    *error = std::string("CUDA: ") + what + ": " + cudaGetErrorString(e);
  return false;
}

std::vector<char> read_file(const std::string &name) {
  std::ifstream in(name, std::ios::binary);
  return std::vector<char>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

} // namespace

struct TrtNet::Impl {
  Logger logger;
  std::unique_ptr<IRuntime> runtime;
  std::unique_ptr<ICudaEngine> engine;
  std::vector<std::unique_ptr<IExecutionContext>> contexts; // one per profile
  cudaStream_t stream = nullptr;
  void *d_in = nullptr, *d_out = nullptr; // on the GPU: one batch
  int64_t *h_in = nullptr;                // page-locked host memory
  float *h_out = nullptr;
  size_t h_out_positions = 0;
  std::vector<char> plan; // a plan built in this run, until it is saved
  std::string plan_file, text;
  bool use_graphs = true;
  std::vector<cudaGraphExec_t> graphs = std::vector<cudaGraphExec_t>(MAX_BATCH + 1, nullptr); // by batch size
  float *h_graph_out = nullptr; // output of the graphs (fixed address, recorded in them)

  ~Impl() {
    for (cudaGraphExec_t g : graphs)
      if (g)
        cudaGraphExecDestroy(g);
    if (h_graph_out)
      cudaFreeHost(h_graph_out);
    contexts.clear();
    engine.reset();
    runtime.reset();
    if (d_in)
      cudaFree(d_in);
    if (d_out)
      cudaFree(d_out);
    if (h_in)
      cudaFreeHost(h_in);
    if (h_out)
      cudaFreeHost(h_out);
    if (stream)
      cudaStreamDestroy(stream);
  }

  // the layout this code expects (a plan of an older version of this file is built again)
  bool usable() const {
    return engine && engine->getNbIOTensors() == 2 && engine->getNbOptimizationProfiles() == NUM_RANGES &&
           engine->getTensorDataType("tokens") == DataType::kINT64 &&
           engine->getTensorDataType("logits") == DataType::kFLOAT;
  }

  bool build(const std::string &onnx_file, std::string *error) {
    std::unique_ptr<IBuilder> builder(createInferBuilder(logger));
    if (!builder) {
      *error = "TensorRT: no builder";
      return false;
    }
    std::unique_ptr<INetworkDefinition> network(builder->createNetworkV2(0));
    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger));
    if (!parser->parseFromFile(onnx_file.c_str(), static_cast<int>(ILogger::Severity::kERROR))) {
      *error = "TensorRT cannot read " + onnx_file;
      for (int i = 0; i < parser->getNbErrors(); ++i)
        *error += std::string("; ") + parser->getError(i)->desc();
      return false;
    }
    std::unique_ptr<IBuilderConfig> config(builder->createBuilderConfig());
    for (const auto &r : RANGES) {
      IOptimizationProfile *profile = builder->createOptimizationProfile();
      profile->setDimensions("tokens", OptProfileSelector::kMIN, Dims2(r[0], PolicyNet::TOKENS));
      profile->setDimensions("tokens", OptProfileSelector::kOPT, Dims2(r[1], PolicyNet::TOKENS));
      profile->setDimensions("tokens", OptProfileSelector::kMAX, Dims2(r[2], PolicyNet::TOKENS));
      config->addOptimizationProfile(profile);
    }
    std::unique_ptr<IHostMemory> memory(builder->buildSerializedNetwork(*network, *config));
    if (!memory) {
      *error = "TensorRT could not build a plan from " + onnx_file;
      return false;
    }
    const char *data = static_cast<const char *>(memory->data());
    plan.assign(data, data + memory->size());
    return true;
  }
};

TrtNet::TrtNet() : impl(std::make_unique<Impl>()) {}
TrtNet::~TrtNet() = default;

std::string TrtNet::description() const { return impl->text; }

bool TrtNet::load(const std::string &onnx_file, bool *built, std::string *error) {
  Impl &s = *impl;
  *built = false;
  cudaDeviceProp prop;
  if (!check(cudaGetDeviceProperties(&prop, 0), "no device", error))
    return false;
  // the plan belongs to one GPU model and one TensorRT version: both are part of its name
  std::string gpu = prop.name;
  for (char &c : gpu)
    if (!std::isalnum(static_cast<unsigned char>(c)))
      c = '_';
  const std::string version = std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR) + "." +
                              std::to_string(NV_TENSORRT_PATCH);
  const std::string stem = onnx_file.size() > 5 && onnx_file.compare(onnx_file.size() - 5, 5, ".onnx") == 0
                               ? onnx_file.substr(0, onnx_file.size() - 5)
                               : onnx_file;
  s.plan_file = stem + "." + gpu + ".trt" + version + ".plan";

  s.runtime.reset(createInferRuntime(s.logger));
  if (!s.runtime) {
    *error = "TensorRT: no runtime";
    return false;
  }
  struct stat onnx_stat, plan_stat;
  const bool have_onnx = stat(onnx_file.c_str(), &onnx_stat) == 0;
  const bool have_plan = stat(s.plan_file.c_str(), &plan_stat) == 0;
  if (have_plan && (!have_onnx || plan_stat.st_mtime >= onnx_stat.st_mtime)) {
    const std::vector<char> blob = read_file(s.plan_file);
    s.engine.reset(s.runtime->deserializeCudaEngine(blob.data(), blob.size()));
    if (!s.usable())
      s.engine.reset();
  }
  if (!s.engine) {
    if (!have_onnx) {
      *error = "no ONNX file " + onnx_file;
      return false;
    }
    if (!s.build(onnx_file, error))
      return false;
    s.engine.reset(s.runtime->deserializeCudaEngine(s.plan.data(), s.plan.size()));
    if (!s.usable()) {
      *error = "TensorRT: the plan built from " + onnx_file + " has an unexpected layout (inputs, outputs, types)";
      return false;
    }
    *built = true;
  }

  if (!check(cudaStreamCreate(&s.stream), "stream", error) ||
      !check(cudaMalloc(&s.d_in, MAX_BATCH * PolicyNet::TOKENS * sizeof(int64_t)), "memory", error) ||
      !check(cudaMalloc(&s.d_out, MAX_BATCH * PolicyNet::OUTPUTS * sizeof(float)), "memory", error) ||
      !check(cudaMallocHost(reinterpret_cast<void **>(&s.h_in), MAX_BATCH * PolicyNet::TOKENS * sizeof(int64_t)),
             "host memory", error) ||
      !check(cudaMallocHost(reinterpret_cast<void **>(&s.h_graph_out), MAX_BATCH * PolicyNet::OUTPUTS * sizeof(float)),
             "host memory", error))
    return false;
  for (int p = 0; p < NUM_RANGES; ++p) {
    std::unique_ptr<IExecutionContext> context(s.engine->createExecutionContext());
    if (!context || !context->setOptimizationProfileAsync(p, s.stream) ||
        !context->setTensorAddress("tokens", s.d_in) || !context->setTensorAddress("logits", s.d_out)) {
      *error = "TensorRT: no execution context for profile " + std::to_string(p);
      return false;
    }
    s.contexts.push_back(std::move(context));
  }
  if (!check(cudaStreamSynchronize(s.stream), "stream", error))
    return false;
  s.text = "TensorRT " + version + " (" + (*built ? "plan built now" : "plan " + s.plan_file) + ")";
  return true;
}

bool TrtNet::save_plan(std::string *error) {
  Impl &s = *impl;
  if (s.plan.empty())
    return true;
  // written under another name first: two engines started together may both build the plan
  const std::string tmp = s.plan_file + ".tmp" + std::to_string(getpid());
  {
    std::ofstream out(tmp, std::ios::binary);
    out.write(s.plan.data(), static_cast<std::streamsize>(s.plan.size()));
    if (!out) {
      if (error)
        *error = "cannot write " + tmp;
      return false;
    }
  }
  if (std::rename(tmp.c_str(), s.plan_file.c_str()) != 0) {
    if (error)
      *error = "cannot write " + s.plan_file;
    return false;
  }
  s.plan.clear();
  s.plan.shrink_to_fit();
  return true;
}

void TrtNet::set_cuda_graphs(bool on) { impl->use_graphs = on; }

namespace {
int profile_of(int m) {
  int p = 0;
  while (m > RANGES[p][2])
    ++p;
  return p;
}
} // namespace

float TrtNet::graph_difference(const int64_t *tokens, int n) {
  n = std::min(n, MAX_BATCH);
  const bool was = impl->use_graphs;
  impl->use_graphs = false;
  const float *a = evaluate(tokens, n);
  std::vector<float> plain(a, a + static_cast<size_t>(n) * PolicyNet::OUTPUTS);
  impl->use_graphs = true;
  const float *g = evaluate(tokens, n);
  impl->use_graphs = was;
  float worst = 0.0f;
  for (size_t i = 0; i < plain.size(); ++i)
    worst = std::max(worst, plain[i] == g[i] ? 0.0f : std::max(std::fabs(plain[i] - g[i]), 1e-30f));
  return worst;
}

const float *TrtNet::evaluate(const int64_t *tokens, int n) {
  Impl &s = *impl;
  if (s.use_graphs && n >= 1 && n <= MAX_BATCH) {
    IExecutionContext *context = s.contexts[profile_of(n)].get();
    std::memcpy(s.h_in, tokens, static_cast<size_t>(n) * PolicyNet::TOKENS * sizeof(int64_t));
    // the context's shape for this size (host-side state; the recorded kernels are for this shape)
    bool ok = context->setInputShape("tokens", Dims2(n, PolicyNet::TOKENS));
    cudaGraphExec_t &exec = s.graphs[n];
    if (ok && !exec) {
      // one normal run first (TensorRT finishes deferred work at the first enqueue of a shape), then record
      const size_t in_bytes = static_cast<size_t>(n) * PolicyNet::TOKENS * sizeof(int64_t);
      const size_t out_bytes = static_cast<size_t>(n) * PolicyNet::OUTPUTS * sizeof(float);
      ok = cudaMemcpyAsync(s.d_in, s.h_in, in_bytes, cudaMemcpyHostToDevice, s.stream) == cudaSuccess &&
           context->enqueueV3(s.stream) && cudaStreamSynchronize(s.stream) == cudaSuccess;
      cudaGraph_t graph = nullptr;
      ok = ok && cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
      if (ok) {
        bool recorded = cudaMemcpyAsync(s.d_in, s.h_in, in_bytes, cudaMemcpyHostToDevice, s.stream) == cudaSuccess &&
                        context->enqueueV3(s.stream) &&
                        cudaMemcpyAsync(s.h_graph_out, s.d_out, out_bytes, cudaMemcpyDeviceToHost, s.stream) ==
                            cudaSuccess;
        ok = cudaStreamEndCapture(s.stream, &graph) == cudaSuccess && recorded &&
             cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess;
        if (graph)
          cudaGraphDestroy(graph);
      }
      if (!ok) {
        cudaGetLastError(); // clear the error; this size falls back to normal calls
        exec = nullptr;
        std::fprintf(stderr, "TensorRT: no CUDA graph for batch %d, normal calls\n", n);
      }
    }
    if (ok && exec) {
      if (cudaGraphLaunch(exec, s.stream) != cudaSuccess || cudaStreamSynchronize(s.stream) != cudaSuccess)
        throw std::runtime_error("TensorRT: graph of batch " + std::to_string(n) + " failed");
      return s.h_graph_out;
    }
  }
  if (static_cast<size_t>(n) > s.h_out_positions) {
    if (s.h_out)
      cudaFreeHost(s.h_out);
    s.h_out = nullptr;
    s.h_out_positions = static_cast<size_t>(std::max(n, MAX_BATCH));
    if (cudaMallocHost(reinterpret_cast<void **>(&s.h_out),
                       s.h_out_positions * PolicyNet::OUTPUTS * sizeof(float)) != cudaSuccess)
      throw std::runtime_error("CUDA: no page-locked host memory");
  }
  for (int done = 0; done < n; done += MAX_BATCH) {
    const int m = std::min(MAX_BATCH, n - done);
    IExecutionContext *context = s.contexts[profile_of(m)].get();
    const size_t in_bytes = static_cast<size_t>(m) * PolicyNet::TOKENS * sizeof(int64_t);
    const size_t out_bytes = static_cast<size_t>(m) * PolicyNet::OUTPUTS * sizeof(float);
    std::memcpy(s.h_in, tokens + static_cast<size_t>(done) * PolicyNet::TOKENS, in_bytes);
    // one stream: copy in, run, copy out, then wait for all three
    bool ok = cudaMemcpyAsync(s.d_in, s.h_in, in_bytes, cudaMemcpyHostToDevice, s.stream) == cudaSuccess;
    ok = ok && context->setInputShape("tokens", Dims2(m, PolicyNet::TOKENS)) && context->enqueueV3(s.stream);
    ok = ok && cudaMemcpyAsync(s.h_out + static_cast<size_t>(done) * PolicyNet::OUTPUTS, s.d_out, out_bytes,
                               cudaMemcpyDeviceToHost, s.stream) == cudaSuccess;
    ok = ok && cudaStreamSynchronize(s.stream) == cudaSuccess;
    if (!ok)
      throw std::runtime_error("TensorRT: evaluating a batch of " + std::to_string(m) + " failed");
  }
  return s.h_out;
}
