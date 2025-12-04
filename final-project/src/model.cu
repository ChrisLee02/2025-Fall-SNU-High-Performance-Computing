#include "model.h"
#include "model_loader.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <random>
#include <cstring>
#include <cfloat>
#include <cuda_runtime.h>

namespace {

constexpr int BLOCK = 256;
__global__ void add_bias_kernel(float* data, const float* bias, size_t rows, size_t cols) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = rows * cols;
    if (idx >= total) return;
    size_t col = idx % cols;
    data[idx] += bias[col];
}

__global__ void embedding_lookup_kernel(const int* ids, const float* embedding,
                                        float* out, int seq_len, int hidden_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * hidden_size;
    if (idx >= total) return;
    int token = idx / hidden_size;
    int d = idx % hidden_size;
    int id = ids[token];
    out[idx] = embedding[id * hidden_size + d];
}

__global__ void causal_mask_kernel(float* scores, int seq_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * seq_len;
    if (idx >= total) return;
    int row = idx / seq_len;
    int col = idx % seq_len;
    if (col > row) scores[idx] = -INFINITY;
}

// MoE helper kernels (duplicated to keep this TU self-contained)
__device__ inline float sigmoidf_device(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void route_topk_kernel(const float* router_logits,
                                  const float* expert_bias,
                                  int* topk_idx,
                                  float* topk_weight,
                                  int num_tokens,
                                  int num_experts,
                                  int num_experts_per_tok,
                                  bool use_bias,
                                  bool norm_topk,
                                  float scaling) {
    int t = blockIdx.x;
    if (t >= num_tokens || threadIdx.x > 0) return;
    float weights[64];
    float scores[64];
    for (int e = 0; e < num_experts; ++e) {
        float logit = router_logits[t * num_experts + e];
        float w = sigmoidf_device(logit);
        weights[e] = w;
        scores[e] = use_bias ? (w + (expert_bias ? expert_bias[e] : 0.0f)) : w;
    }
    float selected[8];
    for (int k = 0; k < num_experts_per_tok; ++k) {
        int best = -1;
        float best_score = -1e20f;
        for (int e = 0; e < num_experts; ++e) {
            if (scores[e] > best_score) {
                best_score = scores[e];
                best = e;
            }
        }
        topk_idx[t * num_experts_per_tok + k] = best;
        selected[k] = weights[best];
        scores[best] = -1e20f;
    }
    if (norm_topk) {
        float sum = 0.0f;
        for (int k = 0; k < num_experts_per_tok; ++k) sum += selected[k];
        if (sum > 1e-6f) {
            for (int k = 0; k < num_experts_per_tok; ++k) selected[k] /= sum;
        }
    }
    for (int k = 0; k < num_experts_per_tok; ++k) {
        topk_weight[t * num_experts_per_tok + k] = selected[k] * scaling;
    }
}

__global__ void fused_w1_w3_gate_kernel(const float* x,
                                        float** w1_ptrs,
                                        float** w3_ptrs,
                                        const int* topk_idx,
                                        float* gate_out,
                                        int hidden_size,
                                        int expert_hidden_size,
                                        int num_experts_per_tok) {
    int tok_k = blockIdx.x;
    int token = tok_k / num_experts_per_tok;
    int k = tok_k % num_experts_per_tok;
    int expert = topk_idx[token * num_experts_per_tok + k];
    const float* x_ptr = x + token * hidden_size;

    for (int d = threadIdx.x; d < expert_hidden_size; d += blockDim.x) {
        const float* w1 = w1_ptrs[expert] + d * hidden_size;
        const float* w3 = w3_ptrs[expert] + d * hidden_size;
        float s1 = 0.0f, s3 = 0.0f;
        for (int h = 0; h < hidden_size; ++h) {
            float xv = x_ptr[h];
            s1 += w1[h] * xv;
            s3 += w3[h] * xv;
        }
        float gate = s1 / (1.0f + expf(-s1));
        int base = tok_k * expert_hidden_size + d;
        gate_out[base] = gate * s3;
    }
}

__global__ void finalize_output_kernel(const float* x,
                                       float** w2_ptrs,
                                       const int* topk_idx,
                                       const float* topk_weight,
                                       const float* gate_out,
                                       float* output,
                                       int hidden_size,
                                       int expert_hidden_size,
                                       int num_experts_per_tok) {
    int token = blockIdx.x;
    for (int h = threadIdx.x; h < hidden_size; h += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < num_experts_per_tok; ++k) {
            int expert = topk_idx[token * num_experts_per_tok + k];
            float weight = topk_weight[token * num_experts_per_tok + k];
            const float* w2 = w2_ptrs[expert] + h * expert_hidden_size;
            const float* gate = gate_out + (token * num_experts_per_tok + k) * expert_hidden_size;
            float sum = 0.0f;
            for (int d = 0; d < expert_hidden_size; ++d) {
                sum += w2[d] * gate[d];
            }
            acc += weight * sum;
        }
        output[token * hidden_size + h] = acc;
    }
}

} // namespace

// Global model loader (definition)
std::unique_ptr<ModelLoader> g_model_loader;

// ============================================================================
// Large Block Implementations - Complex layers and modules
// ============================================================================

// MLP (Feed-Forward Network) implementation
MLP::MLP(const std::string& w1_file, const std::string& w2_file, const std::string& w3_file) {
    w1_ = Tensor::load_from_file(w1_file);
    w2_ = Tensor::load_from_file(w2_file);
    w3_ = Tensor::load_from_file(w3_file);
}

void MLP::forward(const Tensor& x, Tensor& y) {
    // x: (batch, seq_len, hidden_size)
    // w1: (intermediate_size, hidden_size)
    // w3: (intermediate_size, hidden_size)
    // w2: (hidden_size, intermediate_size)
    
    size_t batch = x.size(0);
    size_t seq_len = x.size(1);
    size_t hidden_size = x.size(2);
    size_t intermediate_size = w1_.size(0);
    
    // Flatten batch and seq_len
    Tensor x_flat = x.view({batch * seq_len, hidden_size});
    
    // gate = silu(x @ w1.T)
    Tensor gate({batch * seq_len, intermediate_size});
    tensor_ops::matmul_transposed(x_flat, w1_, gate);
    Tensor gate_silu({batch * seq_len, intermediate_size});
    tensor_ops::silu(gate, gate_silu);
    
    // up = x @ w3.T
    Tensor up({batch * seq_len, intermediate_size});
    tensor_ops::matmul_transposed(x_flat, w3_, up);
    
    // hidden = gate_silu * up
    Tensor hidden({batch * seq_len, intermediate_size});
    tensor_ops::mul(gate_silu, up, hidden);
    
    // y = hidden @ w2.T
    Tensor y_flat({batch * seq_len, hidden_size});
    tensor_ops::matmul_transposed(hidden, w2_, y_flat);
    
    // Reshape and assign to output
    y_flat.reshape({batch, seq_len, hidden_size});
    y = std::move(y_flat);
}

// SparseMoeBlock implementation
SparseMoeBlock::SparseMoeBlock(int layer_idx) {
    // Load gate weights (router)
    std::stringstream ss;
    ss << "layers." << layer_idx << ".feed_forward.gate.weight";
    gate_ = Tensor::load_from_file(ss.str());
    
    // Load expert weights
    experts_.reserve(NUM_EXPERTS);
    for (size_t i = 0; i < NUM_EXPERTS; i++) {
        std::stringstream ss_w1, ss_w2, ss_w3;
        ss_w1 << "layers." << layer_idx << ".feed_forward.experts." << i << ".w1.weight";
        ss_w2 << "layers." << layer_idx << ".feed_forward.experts." << i << ".w2.weight";
        ss_w3 << "layers." << layer_idx << ".feed_forward.experts." << i << ".w3.weight";
        
        experts_.emplace_back(ss_w1.str(), ss_w2.str(), ss_w3.str());
    }

    CHECK_CUDA(cudaMallocManaged(&w1_ptrs_, NUM_EXPERTS * sizeof(float*)));
    CHECK_CUDA(cudaMallocManaged(&w2_ptrs_, NUM_EXPERTS * sizeof(float*)));
    CHECK_CUDA(cudaMallocManaged(&w3_ptrs_, NUM_EXPERTS * sizeof(float*)));
    for (size_t i = 0; i < NUM_EXPERTS; ++i) {
        w1_ptrs_[i] = const_cast<float*>(experts_[i].w1().data());
        w2_ptrs_[i] = const_cast<float*>(experts_[i].w2().data());
        w3_ptrs_[i] = const_cast<float*>(experts_[i].w3().data());
    }
    CHECK_CUDA(cudaStreamCreateWithFlags(&moe_stream_, cudaStreamNonBlocking));
    CHECK_CUDA(cudaEventCreateWithFlags(&router_ready_event_, cudaEventDisableTiming));
    
    // Load expert bias if used
    if (USE_EXPERT_BIAS) {
        std::stringstream ss_bias;
        ss_bias << "layers." << layer_idx << ".feed_forward.expert_bias";
        expert_bias_ = Tensor::load_from_file(ss_bias.str());
    }
}

SparseMoeBlock::~SparseMoeBlock() {
    if (w1_ptrs_) CHECK_CUDA(cudaFree(w1_ptrs_));
    if (w2_ptrs_) CHECK_CUDA(cudaFree(w2_ptrs_));
    if (w3_ptrs_) CHECK_CUDA(cudaFree(w3_ptrs_));
    if (topk_idx_buf_) CHECK_CUDA(cudaFree(topk_idx_buf_));
    if (topk_weight_buf_) CHECK_CUDA(cudaFree(topk_weight_buf_));
    if (gate_out_buf_) CHECK_CUDA(cudaFree(gate_out_buf_));
    if (router_ready_event_) CHECK_CUDA(cudaEventDestroy(router_ready_event_));
    if (moe_stream_) CHECK_CUDA(cudaStreamDestroy(moe_stream_));
}

void SparseMoeBlock::forward(const Tensor& x, Tensor& y, Tensor& router_logits) {
    // x: (batch, seq_len, hidden_size)
    size_t batch = x.size(0);
    size_t seq_len = x.size(1);
    size_t hidden_size = x.size(2);
    
    // Flatten
    Tensor x_flat = x.view({batch * seq_len, hidden_size});
    
    router_logits = Tensor({batch * seq_len, NUM_EXPERTS});
    tensor_ops::matmul_transposed(x_flat, gate_, router_logits);

    int num_tokens = static_cast<int>(batch * seq_len);
    int topk_total = num_tokens * NUM_EXPERTS_PER_TOK;
    ensure_topk_capacity(num_tokens);

    CHECK_CUDA(cudaEventRecord(router_ready_event_, 0));
    CHECK_CUDA(cudaStreamWaitEvent(moe_stream_, router_ready_event_, 0));

    route_topk_kernel<<<num_tokens, 1, 0, moe_stream_>>>(router_logits.data(),
                                                         USE_EXPERT_BIAS ? expert_bias_.data() : nullptr,
                                                         topk_idx_buf_,
                                                         topk_weight_buf_,
                                                         num_tokens,
                                                         NUM_EXPERTS,
                                                         NUM_EXPERTS_PER_TOK,
                                                         USE_EXPERT_BIAS,
                                                         NORM_TOPK_PROB,
                                                         ROUTED_SCALING_FACTOR);
    CHECK_CUDA(cudaGetLastError());

    int expert_hidden_size = static_cast<int>(experts_[0].w1().size(0));
    ensure_gate_capacity(topk_total, expert_hidden_size);
    Tensor gate_out({static_cast<size_t>(topk_total), static_cast<size_t>(expert_hidden_size)},
                    gate_out_buf_, false);

    fused_w1_w3_gate_kernel<<<topk_total, 256, 0, moe_stream_>>>(x_flat.data(), w1_ptrs_, w3_ptrs_,
                                                                 topk_idx_buf_,
                                                                 gate_out.data(),
                                                                 static_cast<int>(hidden_size),
                                                                 expert_hidden_size,
                                                                 NUM_EXPERTS_PER_TOK);
    CHECK_CUDA(cudaGetLastError());

    Tensor y_flat({batch * seq_len, hidden_size});
    finalize_output_kernel<<<num_tokens, 256, 0, moe_stream_>>>(x_flat.data(), w2_ptrs_, topk_idx_buf_,
                                                topk_weight_buf_, gate_out.data(),
                                                y_flat.data(),
                                                static_cast<int>(hidden_size),
                                                expert_hidden_size,
                                                NUM_EXPERTS_PER_TOK);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaStreamSynchronize(moe_stream_));

    y_flat.reshape({batch, seq_len, hidden_size});
    y = std::move(y_flat);
}

void SparseMoeBlock::ensure_topk_capacity(size_t num_tokens) {
    size_t required = num_tokens * NUM_EXPERTS_PER_TOK;
    if (required <= topk_capacity_) return;
    if (topk_idx_buf_) CHECK_CUDA(cudaFree(topk_idx_buf_));
    if (topk_weight_buf_) CHECK_CUDA(cudaFree(topk_weight_buf_));
    topk_capacity_ = required;
    CHECK_CUDA(cudaMallocManaged(&topk_idx_buf_, topk_capacity_ * sizeof(int)));
    CHECK_CUDA(cudaMallocManaged(&topk_weight_buf_, topk_capacity_ * sizeof(float)));
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaMemPrefetchAsync(topk_idx_buf_, topk_capacity_ * sizeof(int), dev, moe_stream_));
    CHECK_CUDA(cudaMemPrefetchAsync(topk_weight_buf_, topk_capacity_ * sizeof(float), dev, moe_stream_));
}

void SparseMoeBlock::ensure_gate_capacity(size_t topk_total, size_t expert_hidden_size) {
    size_t required = topk_total * expert_hidden_size;
    if (required <= gate_capacity_) return;
    if (gate_out_buf_) CHECK_CUDA(cudaFree(gate_out_buf_));
    gate_capacity_ = required;
    CHECK_CUDA(cudaMallocManaged(&gate_out_buf_, gate_capacity_ * sizeof(float)));
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaMemPrefetchAsync(gate_out_buf_, gate_capacity_ * sizeof(float), dev, moe_stream_));
}

// Attention implementation
Attention::Attention(int layer_idx) : layer_idx_(layer_idx) {
    std::stringstream ss_q, ss_k, ss_v, ss_o, ss_q_ln, ss_k_ln;
    ss_q << "layers." << layer_idx << ".self_attn.q_proj.weight";
    ss_k << "layers." << layer_idx << ".self_attn.k_proj.weight";
    ss_v << "layers." << layer_idx << ".self_attn.v_proj.weight";
    ss_o << "layers." << layer_idx << ".self_attn.out_proj.weight";
    ss_q_ln << "layers." << layer_idx << ".self_attn.q_layernorm.weight";
    ss_k_ln << "layers." << layer_idx << ".self_attn.k_layernorm.weight";
    
    q_proj_ = Tensor::load_from_file(ss_q.str());
    k_proj_ = Tensor::load_from_file(ss_k.str());
    v_proj_ = Tensor::load_from_file(ss_v.str());
    o_proj_ = Tensor::load_from_file(ss_o.str());
    
    q_layernorm_ = std::make_unique<RMSNorm>(ss_q_ln.str());
    k_layernorm_ = std::make_unique<RMSNorm>(ss_k_ln.str());
}

void Attention::forward(const Tensor& x, const Tensor& cos, const Tensor& sin,
                       const Tensor* attention_mask, Tensor& output) {
    (void)attention_mask;
    // x: (batch, seq_len, hidden_size)
    size_t batch = x.size(0);
    size_t seq_len = x.size(1);
    size_t hidden_size = x.size(2);
    
    // Flatten
    Tensor x_flat = x.view({batch * seq_len, hidden_size});
    
    // Project Q, K, V
    Tensor q_proj_out({batch * seq_len, NUM_ATTENTION_HEADS * HEAD_DIM});
    Tensor k_proj_out({batch * seq_len, NUM_KEY_VALUE_HEADS * HEAD_DIM});
    Tensor v_proj_out({batch * seq_len, NUM_KEY_VALUE_HEADS * HEAD_DIM});
    
    tensor_ops::matmul_transposed(x_flat, q_proj_, q_proj_out);
    tensor_ops::matmul_transposed(x_flat, k_proj_, k_proj_out);
    tensor_ops::matmul_transposed(x_flat, v_proj_, v_proj_out);
    
    Tensor q_reshaped = q_proj_out.view({batch, seq_len, NUM_ATTENTION_HEADS, HEAD_DIM});
    Tensor k_reshaped = k_proj_out.view({batch, seq_len, NUM_KEY_VALUE_HEADS, HEAD_DIM});
    Tensor v_reshaped = v_proj_out.view({batch, seq_len, NUM_KEY_VALUE_HEADS, HEAD_DIM});

    Tensor q_normed({batch, seq_len, NUM_ATTENTION_HEADS, HEAD_DIM});
    Tensor k_normed({batch, seq_len, NUM_KEY_VALUE_HEADS, HEAD_DIM});
    q_layernorm_->forward(q_reshaped, q_normed);
    k_layernorm_->forward(k_reshaped, k_normed);

    Tensor q({batch, NUM_ATTENTION_HEADS, seq_len, HEAD_DIM});
    Tensor k({batch, NUM_KEY_VALUE_HEADS, seq_len, HEAD_DIM});
    Tensor v({batch, NUM_KEY_VALUE_HEADS, seq_len, HEAD_DIM});
    tensor_ops::transpose_bshd_to_bhsd(q_normed, q);
    tensor_ops::transpose_bshd_to_bhsd(k_normed, k);
    tensor_ops::transpose_bshd_to_bhsd(v_reshaped, v);

    tensor_ops::apply_rotary_pos_emb(q, k, cos, sin);

    Tensor k_repeated({batch, NUM_ATTENTION_HEADS, seq_len, HEAD_DIM});
    Tensor v_repeated({batch, NUM_ATTENTION_HEADS, seq_len, HEAD_DIM});
    tensor_ops::repeat_kv(k, NUM_KEY_VALUE_GROUPS, k_repeated);
    tensor_ops::repeat_kv(v, NUM_KEY_VALUE_GROUPS, v_repeated);

    float scale = 1.0f / std::sqrt((float)HEAD_DIM);
    Tensor attn_output({batch, NUM_ATTENTION_HEADS, seq_len, HEAD_DIM});

    for (size_t b = 0; b < batch; b++) {
        for (size_t h = 0; h < NUM_ATTENTION_HEADS; h++) {
            Tensor q_head({seq_len, HEAD_DIM},
                          q.data() + ((b * NUM_ATTENTION_HEADS + h) * seq_len * HEAD_DIM),
                          false);
            Tensor k_head({seq_len, HEAD_DIM},
                          k_repeated.data() + ((b * NUM_ATTENTION_HEADS + h) * seq_len * HEAD_DIM),
                          false);
            Tensor v_head({seq_len, HEAD_DIM},
                          v_repeated.data() + ((b * NUM_ATTENTION_HEADS + h) * seq_len * HEAD_DIM),
                          false);
            Tensor scores({seq_len, seq_len});
            tensor_ops::matmul_transposed(q_head, k_head, scores);
            tensor_ops::mul_scalar(scores, scale, scores);
            int total = static_cast<int>(seq_len * seq_len);
            causal_mask_kernel<<<(total + BLOCK - 1) / BLOCK, BLOCK>>>(scores.data(), static_cast<int>(seq_len));
            CHECK_CUDA(cudaGetLastError());
            Tensor attn_weights({seq_len, seq_len});
            tensor_ops::softmax(scores, attn_weights, -1);

            Tensor attn_head({seq_len, HEAD_DIM});
            tensor_ops::matmul(attn_weights, v_head, attn_head);
            size_t offset = ((b * NUM_ATTENTION_HEADS + h) * seq_len) * HEAD_DIM;
            CHECK_CUDA(cudaMemcpy(attn_output.data() + offset, attn_head.data(),
                                  seq_len * HEAD_DIM * sizeof(float), cudaMemcpyDeviceToDevice));
        }
    }

    Tensor attn_transposed({batch, seq_len, NUM_ATTENTION_HEADS, HEAD_DIM});
    tensor_ops::transpose_bshd_to_bhsd(attn_output, attn_transposed);
    Tensor attn_flat = attn_transposed.view({batch * seq_len, hidden_size});

    Tensor output_flat({batch * seq_len, hidden_size});
    tensor_ops::matmul_transposed(attn_flat, o_proj_, output_flat);
    output_flat.reshape({batch, seq_len, hidden_size});
    output = std::move(output_flat);
}

// ShortConv implementation
ShortConv::ShortConv(int layer_idx) : layer_idx_(layer_idx) {
    std::stringstream ss_conv, ss_in, ss_out;
    ss_conv << "layers." << layer_idx << ".conv.conv.weight";
    ss_in << "layers." << layer_idx << ".conv.in_proj.weight";
    ss_out << "layers." << layer_idx << ".conv.out_proj.weight";
    
    conv_weight_ = Tensor::load_from_file(ss_conv.str());
    in_proj_weight_ = Tensor::load_from_file(ss_in.str());
    out_proj_weight_ = Tensor::load_from_file(ss_out.str());
    
    // Load biases if they exist
    if (USE_CONV_BIAS) {
        std::stringstream ss_conv_bias, ss_in_bias, ss_out_bias;
        ss_conv_bias << "layers." << layer_idx << ".conv.conv.bias";
        ss_in_bias << "layers." << layer_idx << ".conv.in_proj.bias";
        ss_out_bias << "layers." << layer_idx << ".conv.out_proj.bias";
        
        if (g_model_loader->has_tensor(ss_conv_bias.str())) {
            conv_bias_ = Tensor::load_from_file(ss_conv_bias.str());
        }
        if (g_model_loader->has_tensor(ss_in_bias.str())) {
            in_proj_bias_ = Tensor::load_from_file(ss_in_bias.str());
        }
        if (g_model_loader->has_tensor(ss_out_bias.str())) {
            out_proj_bias_ = Tensor::load_from_file(ss_out_bias.str());
        }
    }
}

void ShortConv::forward(const Tensor& x, Tensor& y) {
    // x: (batch, seq_len, hidden_size)
    // Python: BCx = self.in_proj(x).transpose(-1, -2)
    // Result: (batch, 3*hidden_size, seq_len) for Conv1d
    
    size_t batch = x.size(0);
    size_t seq_len = x.size(1);
    size_t hidden_size = x.size(2);
    
    // Flatten for matmul
    Tensor x_flat = x.view({batch * seq_len, hidden_size});
    
    // in_proj: (batch*seq_len, hidden_size) @ (3*hidden_size, hidden_size)^T -> (batch*seq_len, 3*hidden_size)
    Tensor in_proj_out({batch * seq_len, 3 * hidden_size});
    tensor_ops::matmul_transposed(x_flat, in_proj_weight_, in_proj_out);
    
    // Add bias if present
    if (USE_CONV_BIAS && in_proj_bias_.size() > 0) {
        int total = static_cast<int>(batch * seq_len * 3 * hidden_size);
        add_bias_kernel<<<(total + BLOCK - 1) / BLOCK, BLOCK>>>(in_proj_out.data(),
                                                                in_proj_bias_.data(),
                                                                batch * seq_len,
                                                                3 * hidden_size);
        CHECK_CUDA(cudaGetLastError());
    }
    
    Tensor BCx_seq = in_proj_out.view({batch, seq_len, 3 * hidden_size});
    Tensor BCx({batch, 3 * hidden_size, seq_len});
    tensor_ops::transpose_bsh_to_bhs(BCx_seq, BCx);
    
    Tensor B({batch, hidden_size, seq_len}, BCx.data(), false);
    Tensor C({batch, hidden_size, seq_len}, BCx.data() + hidden_size * seq_len, false);
    Tensor x_gate({batch, hidden_size, seq_len}, BCx.data() + 2 * hidden_size * seq_len, false);
    
    // Bx = B * x_gate (element-wise)
    Tensor Bx({batch, hidden_size, seq_len});
    tensor_ops::mul(B, x_gate, Bx);
    
    // Apply causal conv1d on Bx (expects: batch, channels, seq_len)
    Tensor conv_out({batch, hidden_size, seq_len});
    tensor_ops::causal_conv1d(Bx, conv_weight_, USE_CONV_BIAS ? &conv_bias_ : nullptr, conv_out);
    
    // y_pre = C * conv_out (element-wise)
    Tensor y_pre({batch, hidden_size, seq_len});
    tensor_ops::mul(C, conv_out, y_pre);
    
    Tensor y_pre_transposed({batch, seq_len, hidden_size});
    tensor_ops::transpose_bsh_to_bhs(y_pre, y_pre_transposed);
    
    // out_proj: (batch*seq_len, hidden_size) @ (hidden_size, hidden_size)^T -> (batch*seq_len, hidden_size)
    Tensor y_pre_flat = y_pre_transposed.view({batch * seq_len, hidden_size});
    Tensor y_flat({batch * seq_len, hidden_size});
    tensor_ops::matmul_transposed(y_pre_flat, out_proj_weight_, y_flat);
    
    // Add bias if present
    if (USE_CONV_BIAS && out_proj_bias_.size() > 0) {
        int total = static_cast<int>(batch * seq_len * hidden_size);
        add_bias_kernel<<<(total + BLOCK - 1) / BLOCK, BLOCK>>>(y_flat.data(),
                                                                out_proj_bias_.data(),
                                                                batch * seq_len,
                                                                hidden_size);
        CHECK_CUDA(cudaGetLastError());
    }
    
    // Reshape back to (batch, seq_len, hidden_size)
    y_flat.reshape({batch, seq_len, hidden_size});
    y = std::move(y_flat);
}

// DecoderLayer implementation
DecoderLayer::DecoderLayer(int layer_idx, bool is_attention_layer)
    : layer_idx_(layer_idx), is_attention_layer_(is_attention_layer) {
    
    // Load normalization layers
    std::stringstream ss_norm1, ss_norm2;
    ss_norm1 << "layers." << layer_idx << ".operator_norm.weight";
    ss_norm2 << "layers." << layer_idx << ".ffn_norm.weight";
    
    input_layernorm_ = std::make_unique<RMSNorm>(ss_norm1.str());
    post_attention_layernorm_ = std::make_unique<RMSNorm>(ss_norm2.str());
    
    // Load attention or conv
    if (is_attention_layer) {
        self_attn_ = std::make_unique<Attention>(layer_idx);
    } else {
        short_conv_ = std::make_unique<ShortConv>(layer_idx);
    }
    
    // Load MoE block (only for layers >= num_dense_layers, first layers are dense)
    if (static_cast<size_t>(layer_idx) >= NUM_DENSE_LAYERS) {
        moe_block_ = std::make_unique<SparseMoeBlock>(layer_idx);
    } else {
        // Dense layer - load simple MLP
        std::stringstream ss_w1, ss_w2, ss_w3;
        ss_w1 << "layers." << layer_idx << ".feed_forward.w1.weight";
        ss_w2 << "layers." << layer_idx << ".feed_forward.w2.weight";
        ss_w3 << "layers." << layer_idx << ".feed_forward.w3.weight";
        dense_mlp_ = std::make_unique<MLP>(ss_w1.str(), ss_w2.str(), ss_w3.str());
    }
}

void DecoderLayer::forward(const Tensor& x, const Tensor& cos, const Tensor& sin,
                          const Tensor* attention_mask, Tensor& output) {
    (void)attention_mask;
    // Input norm
    Tensor normed_input(x.shape());
    input_layernorm_->forward(x, normed_input);
    
    // Attention or Conv
    Tensor attn_output(x.shape());
    if (is_attention_layer_) {
        self_attn_->forward(normed_input, cos, sin, attention_mask, attn_output);
    } else {
        short_conv_->forward(normed_input, attn_output);
    }
    
    // Residual connection
    Tensor hidden_states(x.shape());
    tensor_ops::add(x, attn_output, hidden_states);
    
    // Post attention norm
    Tensor normed_hidden(x.shape());
    post_attention_layernorm_->forward(hidden_states, normed_hidden);
    
    // MoE block or dense MLP
    Tensor ffn_output;
    if (moe_block_) {
        // MoE layer (layers >= 2)
        Tensor router_logits;
        moe_block_->forward(normed_hidden, ffn_output, router_logits);
    } else {
        // Dense layer (layers 0-1)
        dense_mlp_->forward(normed_hidden, ffn_output);
    }
    
    // Residual connection
    tensor_ops::add(hidden_states, ffn_output, output);
}

// ============================================================================
// LFM2Model Implementation - Complete model
// ============================================================================

LFM2Model::LFM2Model(const std::string& model_file) {
    std::cout << "Loading LFM2-8B-A1B model from " << model_file << std::endl;
    
    // Initialize global model loader
    g_model_loader = std::make_unique<ModelLoader>(model_file);
    
    load_embeddings();
    load_layers();
    load_output_layers();
    
    // Initialize RoPE
    rotary_emb_ = std::make_unique<RotaryEmbedding>();
    
    std::cout << "Model loaded successfully!" << std::endl;
}

void LFM2Model::load_embeddings() {
    std::cout << "Loading embeddings..." << std::endl;
    embed_tokens_ = Tensor::load_from_file("embed_tokens.weight");
    std::cout << "  Embeddings shape: " << embed_tokens_.size(0) << " x " << embed_tokens_.size(1) << std::endl;
}

void LFM2Model::load_layers() {
    std::cout << "Loading " << NUM_HIDDEN_LAYERS << " decoder layers..." << std::endl;
    
    // Read layer types from config.h LAYER_TYPES array
    // 0 = full_attention, 1 = conv
    layers_.reserve(NUM_HIDDEN_LAYERS);
    for (size_t i = 0; i < NUM_HIDDEN_LAYERS; i++) {
        bool is_attention = (LAYER_TYPES[i] == 0);
        std::cout << "  Layer " << i << ": " << (is_attention ? "Attention" : "Conv") << std::endl;
        layers_.push_back(std::make_unique<DecoderLayer>(i, is_attention));
    }
}

void LFM2Model::load_output_layers() {
    std::cout << "Loading output layers..." << std::endl;
    
    norm_ = std::make_unique<RMSNorm>("embedding_norm.weight");
    
    // LM head might share weights with embeddings
    if (g_model_loader->has_tensor("lm_head.weight")) {
        lm_head_ = Tensor::load_from_file("lm_head.weight");
    } else {
        // Use tied weights (same as embeddings)
        lm_head_ = embed_tokens_;
        std::cout << "  Using tied weights for LM head" << std::endl;
    }
}

void LFM2Model::forward(const std::vector<int>& input_ids, Tensor& logits) {
    size_t batch = 1;
    size_t seq_len = input_ids.size();
    
    // Embedding lookup
    Tensor hidden_states({batch, seq_len, HIDDEN_SIZE});
    int* ids_dev = nullptr;
    CHECK_CUDA(cudaMallocManaged(&ids_dev, seq_len * sizeof(int)));
    std::memcpy(ids_dev, input_ids.data(), seq_len * sizeof(int));
    CHECK_CUDA(cudaDeviceSynchronize());
    int total_embed = static_cast<int>(seq_len * HIDDEN_SIZE);
    embedding_lookup_kernel<<<(total_embed + BLOCK - 1) / BLOCK, BLOCK>>>(
        ids_dev, embed_tokens_.data(), hidden_states.data(),
        static_cast<int>(seq_len), static_cast<int>(HIDDEN_SIZE));
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaFree(ids_dev));
    
    // Compute RoPE embeddings
    Tensor cos({seq_len, HEAD_DIM});
    Tensor sin({seq_len, HEAD_DIM});
    rotary_emb_->forward(seq_len, cos, sin);
    
    // Create causal attention mask (not strictly needed for CPU impl)
    Tensor* attention_mask = nullptr;
    
    // Pass through decoder layers
    for (size_t i = 0; i < NUM_HIDDEN_LAYERS; i++) {
        Tensor output({batch, seq_len, HIDDEN_SIZE});
        layers_[i]->forward(hidden_states, cos, sin, attention_mask, output);
        hidden_states = output;
    }
    
    // Final norm
    Tensor normed_output({batch, seq_len, HIDDEN_SIZE});
    norm_->forward(hidden_states, normed_output);
    
    // LM head projection (only for last token in generation)
    Tensor last_hidden({batch, 1, HIDDEN_SIZE});
    const float* last_ptr = normed_output.data() + (seq_len - 1) * HIDDEN_SIZE;
    CHECK_CUDA(cudaMemcpy(last_hidden.data(), last_ptr, HIDDEN_SIZE * sizeof(float),
                          cudaMemcpyDeviceToDevice));
    
    Tensor last_hidden_flat = last_hidden.view({batch, HIDDEN_SIZE});
    logits = Tensor({batch, VOCAB_SIZE});
    tensor_ops::matmul_transposed(last_hidden_flat, lm_head_, logits);
    CHECK_CUDA(cudaDeviceSynchronize());
}
