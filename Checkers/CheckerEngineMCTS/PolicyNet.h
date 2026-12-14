// Transformer net for the MCTS engine (policy logits and the value head's logit), made by
// Training/scripts/export_transformer.py. Three back ends:
//   LibTorch: the TorchScript file (NAME.pt), on a GPU (bf16) or the CPU;
//   TensorRT: the ONNX file next to it (NAME.onnx, fp16), compiled once per GPU into a plan file kept next to
//             it; ~1.3-1.9x faster on a GPU. Only when the engine was built with TensorRT;
//   own:      the engine's own CUDA kernels (TfCuda.h) with the bare weights NAME.dht. Needs nothing but the
//             NVIDIA driver; the only back end of a build without LibTorch (target DarkHorse-MCTS-own).
//
// Input per position: 32 square tokens from the mover's view (0 empty, 1 own man, 2 own king, 3 opponent man,
// 4 opponent king; bit squares, the position colour-flipped when black is to move). Output: 1024 logits,
// index 32 * from + to in the same view (Move::policy_index_ft), quiet moves and captures; the value head's
// logit is in a slot no move uses (Mcts::VALUE_SLOT).
//
// No engine headers and no LibTorch / TensorRT / CUDA headers here.
#ifndef DH_MCTS_POLICYNET_H
#define DH_MCTS_POLICYNET_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct PolicyNetOptions {
  std::string file;               // NAME.pt (or NAME.onnx / NAME.dht: the same set of files)
  std::string device = "auto";    // "auto" (GPU if there is one), "cuda", "cpu"
  std::string precision = "auto"; // LibTorch: "auto" (bf16 on a GPU, fp32 on the CPU), "bf16", "fp16", "fp32"
  // "auto": TensorRT if it can be used (built in, GPU, NAME.onnx there, precision auto), else the own back end
  // (GPU, NAME.dht there), else LibTorch; "torch"; "trt", "own" (an error if it cannot be used)
  std::string backend = "auto";
  // Own back end: the four big matrix products of every block with int8 operands from NAME.q8
  // (Training/scripts/export_q8.py); an error if the file is missing. Forces the own back end.
  bool q8 = false;
  int max_batch = 16; // the largest batch that will be evaluated (warm-up); PolicyNet::max_batch()
  // Real positions (n * 32 tokens) for the self-checks. TensorRT: a newly built plan is compared with LibTorch
  // (fp32) on them before it is stored and used. TensorRT has produced wrong results silently (see
  // export_transformer.py), so a plan is never trusted unchecked. check = also check a stored plan.
  // Own back end, at every load: the first 8 positions against the exact CPU reference (TfRef.h; check = all
  // of them), and batches of every size up to max_batch against batches of 16 (must be bit-identical).
  std::vector<int64_t> check_tokens;
  bool check = false;
  // Own back end: the weights (the content of a NAME.dht file) from memory instead of the file, e.g. embedded
  // in the binary (the CheckerBoard DLL); `file` is then only a name for messages
  const unsigned char *weights = nullptr;
  size_t weights_size = 0;
  // ... and with q8, the int8 operands (the content of NAME.q8) from memory as well
  const unsigned char *q8_data = nullptr;
  size_t q8_size = 0;
  // TensorRT: CUDA graphs per batch size (see PolicyNetTrt.h); checked at load time against normal calls
  // (identical logits for every batch size up to max_batch), else switched off with a warning
  bool cuda_graphs = true;
};

class PolicyNet {
public:
  static constexpr int TOKENS = 32;
  static constexpr int OUTPUTS = 1024;

  PolicyNet();
  ~PolicyNet();

  bool load(const PolicyNetOptions &options, std::string *error);

  // tokens: n * 32 values; returns n * 1024 logits (float32), valid until the next call
  const float *evaluate(const int64_t *tokens, int n);

  bool loaded() const;
  int max_batch() const; // the options' max_batch: evaluate() takes up to that many positions
  // the net has a value head (own back end: the weights say so; LibTorch / TensorRT: the export wrote
  // NAME.value next to the net)
  bool has_value_head() const;
  std::string description() const; // file, back end, device, precision, self-check

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};

#endif
