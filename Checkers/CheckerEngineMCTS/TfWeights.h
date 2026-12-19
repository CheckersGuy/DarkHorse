// Weights of a transformer net (train_transformer.py) as written by export_transformer.py into NAME.dht, for
// the engine's own CUDA back end (TfCuda.h) and its plain C++ reference (TfRef.h). No LibTorch.
//
// The net: 32 square tokens -> embedding + square embedding -> `layers` pre-norm blocks (layer norm, attention
// over the 32 tokens with an optional smolgen bias, layer norm, feed-forward with GELU) -> layer norm ->
// from-to policy head (1024 logits) and an optional value head (its logit goes into output `value_slot`).
#ifndef DH_MCTS_TFWEIGHTS_H
#define DH_MCTS_TFWEIGHTS_H

#include <cstdint>
#include <string>
#include <vector>

struct TfConfig {
  int layers = 0, dim = 0, heads = 0, ff = 0; // ff: the feed-forward width as a factor (<= 16: ff * dim) or
                                              // itself (> 16, a multiple of 64: train_transformer.py --ff-hidden)
  int ffw() const { return ff <= 16 ? ff * dim : ff; }
  int head_dim = 0;                           // policy head: query / key size
  int smol_channels = 0, smol_hidden = 0, smol_gen = 0; // smolgen (channels 0 = none)
  int value_head = 0;                         // 0 none, 1 mean, 2 flat
  int value_bins = 0;                         // categorical value head (train_transformer.py --value-bins N): the
                                              // last layer gives N bucket logits over win probability [0, 1], the
                                              // value is the logit of their softmax-weighted mean; 0 = one logit
                                              // (2..128 buckets)
  int pol_embed = 0;
  bool mix_ffn = false;                       // board mixing before the feed-forward layer (train_transformer.py
                                              // --canon c): y + w0 y + sum_d w_d y[diagonal neighbour d] after the
                                              // second layer norm (header version 1 + 256)
  int file_dtype = 0;                         // 0 fp32, 1 fp16 (what the file holds; in memory everything is float)
  bool slim = false;                          // the file leaves out the four big products of every block (q / k / v,
                                              // projection, both feed-forward layers): their weights exist only as
                                              // int8 operands (NAME.q8), which must then be loaded and used
                                              // (header field 12 + 256; Training/scripts/slim_dht.py)
  int value_slot = 12;
  static constexpr int TOKENS = 32, KINDS = 5, OUTPUTS = 1024;
};

struct TfLayer {
  std::vector<float> n1w, n1b, qkvw, qkvb, projw, projb, n2w, n2b, ff1w, ff1b, ff2w, ff2b;
  std::vector<float> mixw; // board mixing [5, dim] (TfConfig::mix_ffn): self, then the 4 diagonal directions
  // smolgen: compress [channels, dim], hidden [hidden, 32 * channels], gen_from [heads * gen, hidden]
  std::vector<float> sm_compress, sm_hidden_w, sm_hidden_b, sm_ln1w, sm_ln1b, sm_gen_w, sm_gen_b, sm_ln2w, sm_ln2b;
};

// One of the four big products of a block with int8 operands (NAME.q8, Training/scripts/export_q8.py):
//   code[j] = clamp(round((x[j] - m[j]) * r[j]), lo, hi)       round half to even; lo / hi = -127 / 127 or 0 / 255
//   y[o]    = (sum_j code[j] * w[o, j]) * oscale[o] + bias[o]  the sum is exact
struct TfQSite {
  int k = 0, n = 0, lo = 0, hi = 0;
  std::vector<float> m, r, oscale, bias;
  std::vector<signed char> w; // [n, k]
};
enum { TF_Q_QKV = 0, TF_Q_PROJ = 1, TF_Q_FF1 = 2, TF_Q_FF2 = 3 };

struct TfWeights {
  TfConfig cfg;
  std::vector<float> tok, sq; // [5, dim], [32, dim]
  std::vector<TfLayer> layers;
  std::vector<float> smol_gen; // [1024, gen], shared by all layers
  std::vector<float> normw, normb;
  std::vector<float> pqw, pqb, pkw, pkb; // [head_dim, dim]
  // value head, flat: v0 [32, dim] per token, v1 [128, 32 * 32], v2 [1, 128] (categorical: [N, 128], N biases)
  std::vector<float> v0w, v0b, v1w, v1b, v2w, v2b;
  std::string file;
  // int8 operands of the products qkv, proj, ff1, ff2 of every layer ([4 * layer + TF_Q_...]); empty: none
  std::vector<TfQSite> q8;
  // Smolgen's compress projection as a fifth int8 product per layer on the q / k / v product's input codes
  // (made by load_q8 from the float weights and that product's m and r, so the layer norm before it writes
  // codes only); empty: it stays an fp16 product (no smolgen, or environment DH_TF_Q8_FLOAT_SMOLGEN=1, which
  // is what PyTorch's int8 simulation computes)
  std::vector<TfQSite> q8c;
  std::string q8_file;
  bool load_q8(const std::string &path, std::string *error); // after load(); sizes must match the net
  // the same from memory (the content of a NAME.q8 file, e.g. embedded in the CheckerBoard DLL); name: for messages
  bool load_q8(const unsigned char *data, size_t size, const std::string &name, std::string *error);

  bool load(const std::string &path, std::string *error);
  // the same from memory (a weights file embedded in the binary); name: for messages and `file`
  bool load(const unsigned char *data, size_t size, const std::string &name, std::string *error);
  std::string description() const; // "8 x 512, 8 heads, smolgen, value head, 27.2M weights"
  size_t count() const;            // number of weights
};

// IEEE half <-> float (round to nearest even), for the fp16 file format and the GPU's fp16 weights
float tf_half_to_float(uint16_t h);
// the diagonal neighbour of square token t (mover's view, as train_transformer._move_graph_tables) in direction d
// (0 up-left, 1 up-right, 2 down-left, 3 down-right); -1 = off the board
int tf_neighbour(int t, int d);
uint16_t tf_float_to_half(float f);

#endif
