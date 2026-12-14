// The engine's own CUDA back end for the transformer net: kernels of this project (tf_kernels.cu, as PTX)
// run through the CUDA driver API (CudaDriver.h). Needs only the NVIDIA driver at run time.
#ifndef DH_MCTS_TFCUDA_H
#define DH_MCTS_TFCUDA_H

#include "TfRef.h"
#include "TfWeights.h"

#include <memory>
#include <string>
#include <vector>

struct TfCudaOptions {
  int device = 0;
  int max_batch = 64;   // positions per call
  bool l2_window = true; // keep the residual stream in the L2 cache (up to a third of it)
  bool q8 = true;        // weights with int8 operands (TfWeights::q8): use them for the four big products
  std::string ptx_file; // development: kernels from this PTX file (also environment DH_TF_PTX)
};

struct TfCudaPhase {
  std::string name, note; // note: how a matrix product was cut up
  double microseconds;
};

class TfCuda {
public:
  TfCuda();
  ~TfCuda();
  TfCuda(const TfCuda &) = delete;
  TfCuda &operator=(const TfCuda &) = delete;

  bool load(const TfWeights &weights, const TfCudaOptions &options, std::string *error);
  // tokens: n x 32 square states, out: n x 1024 (as tf_reference); n <= max_batch
  bool evaluate(const unsigned char *tokens, int n, float *out, std::string *error = nullptr);
  // the same, stopping after every phase to copy its result into the trace (TfRef.h's names; the policy
  // queries and keys are one tensor "pqk" [n, 32, 2 head_dim] here)
  bool evaluate_traced(const unsigned char *tokens, int n, float *out, TfTrace *trace, std::string *error = nullptr);
  std::string description() const; // "RTX 3060 Ti, compute 8.6, ..."
  int max_batch() const;
  // development: time of every phase of the pass for n positions (fastest of `reps` runs)
  std::vector<TfCudaPhase> profile(const unsigned char *tokens, int n, int reps);
  // development: microseconds of one matrix product rows x n x k in steady state, cut as given (0 = chosen by
  // the back end): wm / wn warps along the rows / columns of a rectangle, `cols` column ranges per row band
  double bench_gemm(int rows, int n, int k, int wm, int wn, int cols, int reps, std::string *note = nullptr);

  // development: one product with int8 operands on random data against the exact integer sums
  bool check_qgemm(int rows, int n, int k, unsigned seed, std::string *report);

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};

#endif
