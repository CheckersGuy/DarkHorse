// Plain C++ forward pass of the transformer net (TfWeights.h), computed in double precision: the yardstick for
// the CUDA back end (TfCuda.h). Slow by design (about a second per position and thread); only for tests.
#ifndef DH_MCTS_TFREF_H
#define DH_MCTS_TFREF_H

#include "TfWeights.h"

#include <map>
#include <string>
#include <vector>

// Intermediate tensors of a reference pass over the whole batch (row-major, batch first), by name:
//   embed [n, 32, d]                                  token + square embedding
//   L<i>.x [n, 32, d]   L<i>.qkv [n, 32, 3 d]         first layer norm, its q / k / v projection
//   L<i>.bias [n, heads, 32, 32]                      smolgen attention bias (only with smolgen)
//   L<i>.attn [n, 32, d]   L<i>.hmid [n, 32, d]       attention output, stream after the attention
//   L<i>.y [n, 32, d]   L<i>.f [n, 32, ff d]          second layer norm, feed-forward hidden layer after GELU
//   L<i>.h [n, 32, d]                                 stream after the layer
//   hn [n, 32, d]   pq, pk [n, 32, head_dim]          final layer norm, policy queries / keys
struct TfTrace {
  std::map<std::string, std::vector<float>> tensors;
};

struct TfRefOptions {
  int threads = 0; // 0 = all cores
  // Round every tensor the CUDA back end keeps in fp16 (layer-norm outputs, q / k / v, attention weights and
  // output, the feed-forward hidden layer, the smolgen and head intermediates) to fp16; the stream itself, the
  // attention scores and all sums stay exact. Shows what the fp16 plan costs before any rounding of the sums.
  bool half_activations = false;
  TfTrace *trace = nullptr;
  std::map<std::string, double> *range = nullptr; // largest |value| per kind of tensor (names without "L<i>.")
};

// tokens: n x 32 square states (0 empty, 1 own man, 2 own king, 3 opponent man, 4 opponent king);
// out: n x 1024 from-to logits, the value logit in output cfg.value_slot (as export_transformer.py).
void tf_reference(const TfWeights &w, const unsigned char *tokens, int n, float *out,
                  const TfRefOptions &options = TfRefOptions());

#endif
