// TensorRT back end of the policy net (internal to PolicyNet.cpp; compiled only when CMake finds TensorRT:
// DH_MCTS_TRT). No TensorRT headers here.
#ifndef DH_MCTS_POLICYNET_TRT_H
#define DH_MCTS_POLICYNET_TRT_H

#include <cstdint>
#include <memory>
#include <string>

class TrtNet {
public:
  static constexpr int MAX_BATCH = 64; // larger batches are evaluated in parts

  TrtNet();
  ~TrtNet();

  // Loads the plan (the net compiled for this GPU and TensorRT version) stored next to the ONNX file, or
  // builds it from the ONNX file (tens of seconds). *built = a new plan was built; it is not on disk yet:
  // the caller checks its results and then calls save_plan().
  bool load(const std::string &onnx_file, bool *built, std::string *error);
  bool save_plan(std::string *error);

  // tokens: n * 32 values; returns n * 1024 logits (float32), valid until the next call
  const float *evaluate(const int64_t *tokens, int n);

  // CUDA graphs (default on): the first call of each batch size (up to MAX_BATCH) records copy in, net and
  // copy out as a CUDA graph; later calls of that size replay it with one launch instead of one per kernel.
  // Same kernels, same results.
  void set_cuda_graphs(bool on);
  // test: evaluate with and without the graph and compare; returns the largest difference (0 = identical)
  float graph_difference(const int64_t *tokens, int n);

  std::string description() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};

#endif
