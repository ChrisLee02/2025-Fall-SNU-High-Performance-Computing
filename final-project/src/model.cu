#include "model.h"
#include "model_loader.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <random>
#include <cstring>
#include <cfloat>
#include <vector>
#include <mpi.h>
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
MLP::MLP(const std::string& w1_file, const std::string& w2_file, const std::string& w3_file, int device_id)
    : device_id_(device_id) {
    w1_ = Tensor::load_from_file(w1_file, device_id_);
    w2_ = Tensor::load_from_file(w2_file, device_id_);
    w3_ = Tensor::load_from_file(w3_file, device_id_);
}

void MLP::forward(const Tensor& x, Tensor& y, cudaStream_t stream) {
    CHECK_CUDA(cudaSetDevice(device_id_));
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
    Tensor gate({batch * seq_len, intermediate_size}, device_id_);
    tensor_ops::matmul_transposed(x_flat, w1_, gate, stream);
    Tensor gate_silu({batch * seq_len, intermediate_size}, device_id_);
    tensor_ops::silu(gate, gate_silu, stream);
    
    // up = x @ w3.T
    Tensor up({batch * seq_len, intermediate_size}, device_id_);
    tensor_ops::matmul_transposed(x_flat, w3_, up, stream);
    
    // hidden = gate_silu * up
    Tensor hidden({batch * seq_len, intermediate_size}, device_id_);
    tensor_ops::mul(gate_silu, up, hidden, stream);
    
    // y = hidden @ w2.T
    Tensor y_flat({batch * seq_len, hidden_size}, device_id_);
    tensor_ops::matmul_transposed(hidden, w2_, y_flat, stream);
    
    // Reshape and assign to output
    y_flat.reshape({batch, seq_len, hidden_size});
    y = std::move(y_flat);
}

// SparseMoeBlock implementation
SparseMoeBlock::SparseMoeBlock(int layer_idx, int device_id) : device_id_(device_id) {
    // Load gate weights (router)
    std::stringstream ss;
    ss << "layers." << layer_idx << ".feed_forward.gate.weight";
    gate_ = Tensor::load_from_file(ss.str(), device_id_);
    
    // Load expert weights
    experts_.reserve(NUM_EXPERTS);
    for (size_t i = 0; i < NUM_EXPERTS; i++) {
        std::stringstream ss_w1, ss_w2, ss_w3;
        ss_w1 << "layers." << layer_idx << ".feed_forward.experts." << i << ".w1.weight";
        ss_w2 << "layers." << layer_idx << ".feed_forward.experts." << i << ".w2.weight";
        ss_w3 << "layers." << layer_idx << ".feed_forward.experts." << i << ".w3.weight";
        
        experts_.emplace_back(ss_w1.str(), ss_w2.str(), ss_w3.str(), device_id_);
    }

    std::vector<float*> h_w1(NUM_EXPERTS);
    std::vector<float*> h_w2(NUM_EXPERTS);
    std::vector<float*> h_w3(NUM_EXPERTS);
    for (size_t i = 0; i < NUM_EXPERTS; ++i) {
        h_w1[i] = const_cast<float*>(experts_[i].w1().data());
        h_w2[i] = const_cast<float*>(experts_[i].w2().data());
        h_w3[i] = const_cast<float*>(experts_[i].w3().data());
    }
    CHECK_CUDA(cudaSetDevice(device_id_));
    CHECK_CUDA(cudaMalloc(&w1_ptrs_, NUM_EXPERTS * sizeof(float*)));
    CHECK_CUDA(cudaMalloc(&w2_ptrs_, NUM_EXPERTS * sizeof(float*)));
    CHECK_CUDA(cudaMalloc(&w3_ptrs_, NUM_EXPERTS * sizeof(float*)));
    CHECK_CUDA(cudaMemcpyAsync(w1_ptrs_, h_w1.data(), NUM_EXPERTS * sizeof(float*),
                               cudaMemcpyHostToDevice, 0));
    CHECK_CUDA(cudaMemcpyAsync(w2_ptrs_, h_w2.data(), NUM_EXPERTS * sizeof(float*),
                               cudaMemcpyHostToDevice, 0));
    CHECK_CUDA(cudaMemcpyAsync(w3_ptrs_, h_w3.data(), NUM_EXPERTS * sizeof(float*),
                               cudaMemcpyHostToDevice, 0));
    CHECK_CUDA(cudaStreamSynchronize(0));
    
    // Load expert bias if used
    if (USE_EXPERT_BIAS) {
        std::stringstream ss_bias;
        ss_bias << "layers." << layer_idx << ".feed_forward.expert_bias";
        expert_bias_ = Tensor::load_from_file(ss_bias.str(), device_id_);
    }
}

SparseMoeBlock::~SparseMoeBlock() {
    CHECK_CUDA(cudaSetDevice(device_id_));
    if (w1_ptrs_) CHECK_CUDA(cudaFree(w1_ptrs_));
    if (w2_ptrs_) CHECK_CUDA(cudaFree(w2_ptrs_));
    if (w3_ptrs_) CHECK_CUDA(cudaFree(w3_ptrs_));
    if (topk_idx_buf_) CHECK_CUDA(cudaFree(topk_idx_buf_));
    if (topk_weight_buf_) CHECK_CUDA(cudaFree(topk_weight_buf_));
    if (gate_out_buf_) CHECK_CUDA(cudaFree(gate_out_buf_));
}

void SparseMoeBlock::forward(const Tensor& x, Tensor& y, Tensor& router_logits, cudaStream_t stream) {
    CHECK_CUDA(cudaSetDevice(device_id_));
    // x: (batch, seq_len, hidden_size)
    size_t batch = x.size(0);
    size_t seq_len = x.size(1);
    size_t hidden_size = x.size(2);
    
    // Flatten
    Tensor x_flat = x.view({batch * seq_len, hidden_size});
    
    router_logits = Tensor({batch * seq_len, NUM_EXPERTS}, device_id_);
    tensor_ops::matmul_transposed(x_flat, gate_, router_logits, stream);

    int num_tokens = static_cast<int>(batch * seq_len);
    int topk_total = num_tokens * NUM_EXPERTS_PER_TOK;
    ensure_topk_capacity(num_tokens, stream);

    route_topk_kernel<<<num_tokens, 1, 0, stream>>>(router_logits.data(),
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
    ensure_gate_capacity(topk_total, expert_hidden_size, stream);
    Tensor gate_out({static_cast<size_t>(topk_total), static_cast<size_t>(expert_hidden_size)},
                    gate_out_buf_, false, device_id_);

    fused_w1_w3_gate_kernel<<<topk_total, 256, 0, stream>>>(x_flat.data(), w1_ptrs_, w3_ptrs_,
                                                                 topk_idx_buf_,
                                                                 gate_out.data(),
                                                                 static_cast<int>(hidden_size),
                                                                 expert_hidden_size,
                                                                 NUM_EXPERTS_PER_TOK);
    CHECK_CUDA(cudaGetLastError());

    Tensor y_flat({batch * seq_len, hidden_size}, device_id_);
    finalize_output_kernel<<<num_tokens, 256, 0, stream>>>(x_flat.data(), w2_ptrs_, topk_idx_buf_,
                                                topk_weight_buf_, gate_out.data(),
                                                y_flat.data(),
                                                static_cast<int>(hidden_size),
                                                expert_hidden_size,
                                                NUM_EXPERTS_PER_TOK);
    CHECK_CUDA(cudaGetLastError());

    y_flat.reshape({batch, seq_len, hidden_size});
    y = std::move(y_flat);
}

void SparseMoeBlock::ensure_topk_capacity(size_t num_tokens, cudaStream_t stream) {
    (void)stream;
    size_t required = num_tokens * NUM_EXPERTS_PER_TOK;
    if (required <= topk_capacity_) return;
    if (topk_idx_buf_) CHECK_CUDA(cudaFree(topk_idx_buf_));
    if (topk_weight_buf_) CHECK_CUDA(cudaFree(topk_weight_buf_));
    topk_capacity_ = required;
    CHECK_CUDA(cudaSetDevice(device_id_));
    CHECK_CUDA(cudaMalloc(&topk_idx_buf_, topk_capacity_ * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&topk_weight_buf_, topk_capacity_ * sizeof(float)));
}

void SparseMoeBlock::ensure_gate_capacity(size_t topk_total, size_t expert_hidden_size, cudaStream_t stream) {
    (void)stream;
    size_t required = topk_total * expert_hidden_size;
    if (required <= gate_capacity_) return;
    if (gate_out_buf_) CHECK_CUDA(cudaFree(gate_out_buf_));
    gate_capacity_ = required;
    CHECK_CUDA(cudaSetDevice(device_id_));
    CHECK_CUDA(cudaMalloc(&gate_out_buf_, gate_capacity_ * sizeof(float)));
}

// Attention implementation
Attention::Attention(int layer_idx, int device_id) : layer_idx_(layer_idx), device_id_(device_id) {
    std::stringstream ss_q, ss_k, ss_v, ss_o, ss_q_ln, ss_k_ln;
    ss_q << "layers." << layer_idx << ".self_attn.q_proj.weight";
    ss_k << "layers." << layer_idx << ".self_attn.k_proj.weight";
    ss_v << "layers." << layer_idx << ".self_attn.v_proj.weight";
    ss_o << "layers." << layer_idx << ".self_attn.out_proj.weight";
    ss_q_ln << "layers." << layer_idx << ".self_attn.q_layernorm.weight";
    ss_k_ln << "layers." << layer_idx << ".self_attn.k_layernorm.weight";
    
    q_proj_ = Tensor::load_from_file(ss_q.str(), device_id_);
    k_proj_ = Tensor::load_from_file(ss_k.str(), device_id_);
    v_proj_ = Tensor::load_from_file(ss_v.str(), device_id_);
    o_proj_ = Tensor::load_from_file(ss_o.str(), device_id_);
    
    q_layernorm_ = std::make_unique<RMSNorm>(ss_q_ln.str(), device_id_);
    k_layernorm_ = std::make_unique<RMSNorm>(ss_k_ln.str(), device_id_);
}

void Attention::forward(const Tensor& x, const Tensor& cos, const Tensor& sin,
                       const Tensor* attention_mask, Tensor& output, cudaStream_t stream) {
    CHECK_CUDA(cudaSetDevice(device_id_));
    (void)attention_mask;
    // x: (batch, seq_len, hidden_size)
    size_t batch = x.size(0);
    size_t seq_len = x.size(1);
    size_t hidden_size = x.size(2);
    
    // Flatten
    Tensor x_flat = x.view({batch * seq_len, hidden_size});
    
    // Project Q, K, V
    Tensor q_proj_out({batch * seq_len, NUM_ATTENTION_HEADS * HEAD_DIM}, device_id_);
    Tensor k_proj_out({batch * seq_len, NUM_KEY_VALUE_HEADS * HEAD_DIM}, device_id_);
    Tensor v_proj_out({batch * seq_len, NUM_KEY_VALUE_HEADS * HEAD_DIM}, device_id_);
    
    tensor_ops::matmul_transposed(x_flat, q_proj_, q_proj_out, stream);
    tensor_ops::matmul_transposed(x_flat, k_proj_, k_proj_out, stream);
    tensor_ops::matmul_transposed(x_flat, v_proj_, v_proj_out, stream);
    
    Tensor q_reshaped = q_proj_out.view({batch, seq_len, NUM_ATTENTION_HEADS, HEAD_DIM});
    Tensor k_reshaped = k_proj_out.view({batch, seq_len, NUM_KEY_VALUE_HEADS, HEAD_DIM});
    Tensor v_reshaped = v_proj_out.view({batch, seq_len, NUM_KEY_VALUE_HEADS, HEAD_DIM});

    Tensor q_normed({batch, seq_len, NUM_ATTENTION_HEADS, HEAD_DIM}, device_id_);
    Tensor k_normed({batch, seq_len, NUM_KEY_VALUE_HEADS, HEAD_DIM}, device_id_);
    q_layernorm_->forward(q_reshaped, q_normed, stream);
    k_layernorm_->forward(k_reshaped, k_normed, stream);

    Tensor q({batch, NUM_ATTENTION_HEADS, seq_len, HEAD_DIM}, device_id_);
    Tensor k({batch, NUM_KEY_VALUE_HEADS, seq_len, HEAD_DIM}, device_id_);
    Tensor v({batch, NUM_KEY_VALUE_HEADS, seq_len, HEAD_DIM}, device_id_);
    tensor_ops::transpose_bshd_to_bhsd(q_normed, q, stream);
    tensor_ops::transpose_bshd_to_bhsd(k_normed, k, stream);
    tensor_ops::transpose_bshd_to_bhsd(v_reshaped, v, stream);

    tensor_ops::apply_rotary_pos_emb(q, k, cos, sin, stream);

    Tensor k_repeated({batch, NUM_ATTENTION_HEADS, seq_len, HEAD_DIM}, device_id_);
    Tensor v_repeated({batch, NUM_ATTENTION_HEADS, seq_len, HEAD_DIM}, device_id_);
    tensor_ops::repeat_kv(k, NUM_KEY_VALUE_GROUPS, k_repeated, stream);
    tensor_ops::repeat_kv(v, NUM_KEY_VALUE_GROUPS, v_repeated, stream);

    float scale = 1.0f / std::sqrt((float)HEAD_DIM);
    Tensor attn_output({batch, NUM_ATTENTION_HEADS, seq_len, HEAD_DIM}, device_id_);

    for (size_t b = 0; b < batch; b++) {
        for (size_t h = 0; h < NUM_ATTENTION_HEADS; h++) {
            Tensor q_head({seq_len, HEAD_DIM},
                          q.data() + ((b * NUM_ATTENTION_HEADS + h) * seq_len * HEAD_DIM),
                          false, device_id_);
            Tensor k_head({seq_len, HEAD_DIM},
                          k_repeated.data() + ((b * NUM_ATTENTION_HEADS + h) * seq_len * HEAD_DIM),
                          false, device_id_);
            Tensor v_head({seq_len, HEAD_DIM},
                          v_repeated.data() + ((b * NUM_ATTENTION_HEADS + h) * seq_len * HEAD_DIM),
                          false, device_id_);
            Tensor scores({seq_len, seq_len}, device_id_);
            tensor_ops::matmul_transposed(q_head, k_head, scores, stream);
            tensor_ops::mul_scalar(scores, scale, scores, stream);
            int total = static_cast<int>(seq_len * seq_len);
            causal_mask_kernel<<<(total + BLOCK - 1) / BLOCK, BLOCK, 0, stream>>>(scores.data(), static_cast<int>(seq_len));
            CHECK_CUDA(cudaGetLastError());
            Tensor attn_weights({seq_len, seq_len}, device_id_);
            tensor_ops::softmax(scores, attn_weights, -1, stream);

            Tensor attn_head({seq_len, HEAD_DIM}, device_id_);
            tensor_ops::matmul(attn_weights, v_head, attn_head, stream);
            size_t offset = ((b * NUM_ATTENTION_HEADS + h) * seq_len) * HEAD_DIM;
            CHECK_CUDA(cudaMemcpyAsync(attn_output.data() + offset, attn_head.data(),
                                  seq_len * HEAD_DIM * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
    }

    Tensor attn_transposed({batch, seq_len, NUM_ATTENTION_HEADS, HEAD_DIM}, device_id_);
    tensor_ops::transpose_bshd_to_bhsd(attn_output, attn_transposed, stream);
    Tensor attn_flat = attn_transposed.view({batch * seq_len, hidden_size});

    Tensor output_flat({batch * seq_len, hidden_size}, device_id_);
    tensor_ops::matmul_transposed(attn_flat, o_proj_, output_flat, stream);
    output_flat.reshape({batch, seq_len, hidden_size});
    output = std::move(output_flat);
}

// ShortConv implementation
ShortConv::ShortConv(int layer_idx, int device_id) : layer_idx_(layer_idx), device_id_(device_id) {
    std::stringstream ss_conv, ss_in, ss_out;
    ss_conv << "layers." << layer_idx << ".conv.conv.weight";
    ss_in << "layers." << layer_idx << ".conv.in_proj.weight";
    ss_out << "layers." << layer_idx << ".conv.out_proj.weight";
    
    conv_weight_ = Tensor::load_from_file(ss_conv.str(), device_id_);
    in_proj_weight_ = Tensor::load_from_file(ss_in.str(), device_id_);
    out_proj_weight_ = Tensor::load_from_file(ss_out.str(), device_id_);
    
    // Load biases if they exist
    if (USE_CONV_BIAS) {
        std::stringstream ss_conv_bias, ss_in_bias, ss_out_bias;
        ss_conv_bias << "layers." << layer_idx << ".conv.conv.bias";
        ss_in_bias << "layers." << layer_idx << ".conv.in_proj.bias";
        ss_out_bias << "layers." << layer_idx << ".conv.out_proj.bias";
        
        if (g_model_loader->has_tensor(ss_conv_bias.str())) {
            conv_bias_ = Tensor::load_from_file(ss_conv_bias.str(), device_id_);
        }
        if (g_model_loader->has_tensor(ss_in_bias.str())) {
            in_proj_bias_ = Tensor::load_from_file(ss_in_bias.str(), device_id_);
        }
        if (g_model_loader->has_tensor(ss_out_bias.str())) {
            out_proj_bias_ = Tensor::load_from_file(ss_out_bias.str(), device_id_);
        }
    }
}

void ShortConv::forward(const Tensor& x, Tensor& y, cudaStream_t stream) {
    CHECK_CUDA(cudaSetDevice(device_id_));
    // x: (batch, seq_len, hidden_size)
    // Python: BCx = self.in_proj(x).transpose(-1, -2)
    // Result: (batch, 3*hidden_size, seq_len) for Conv1d
    
    size_t batch = x.size(0);
    size_t seq_len = x.size(1);
    size_t hidden_size = x.size(2);
    
    // Flatten for matmul
    Tensor x_flat = x.view({batch * seq_len, hidden_size});
    
    // in_proj: (batch*seq_len, hidden_size) @ (3*hidden_size, hidden_size)^T -> (batch*seq_len, 3*hidden_size)
    Tensor in_proj_out({batch * seq_len, 3 * hidden_size}, device_id_);
    tensor_ops::matmul_transposed(x_flat, in_proj_weight_, in_proj_out, stream);
    
    // Add bias if present
    if (USE_CONV_BIAS && in_proj_bias_.size() > 0) {
        int total = static_cast<int>(batch * seq_len * 3 * hidden_size);
        add_bias_kernel<<<(total + BLOCK - 1) / BLOCK, BLOCK, 0, stream>>>(in_proj_out.data(),
                                                                in_proj_bias_.data(),
                                                                batch * seq_len,
                                                                3 * hidden_size);
        CHECK_CUDA(cudaGetLastError());
    }
    
    Tensor BCx_seq = in_proj_out.view({batch, seq_len, 3 * hidden_size});
    Tensor BCx({batch, 3 * hidden_size, seq_len}, device_id_);
    tensor_ops::transpose_bsh_to_bhs(BCx_seq, BCx, stream);
    
    Tensor B({batch, hidden_size, seq_len}, BCx.data(), false, device_id_);
    Tensor C({batch, hidden_size, seq_len}, BCx.data() + hidden_size * seq_len, false, device_id_);
    Tensor x_gate({batch, hidden_size, seq_len}, BCx.data() + 2 * hidden_size * seq_len, false, device_id_);
    
    // Bx = B * x_gate (element-wise)
    Tensor Bx({batch, hidden_size, seq_len}, device_id_);
    tensor_ops::mul(B, x_gate, Bx, stream);
    
    // Apply causal conv1d on Bx (expects: batch, channels, seq_len)
    Tensor conv_out({batch, hidden_size, seq_len}, device_id_);
    tensor_ops::causal_conv1d(Bx, conv_weight_, USE_CONV_BIAS ? &conv_bias_ : nullptr, conv_out, stream);
    
    // y_pre = C * conv_out (element-wise)
    Tensor y_pre({batch, hidden_size, seq_len}, device_id_);
    tensor_ops::mul(C, conv_out, y_pre, stream);
    
    Tensor y_pre_transposed({batch, seq_len, hidden_size}, device_id_);
    tensor_ops::transpose_bsh_to_bhs(y_pre, y_pre_transposed, stream);
    
    // out_proj: (batch*seq_len, hidden_size) @ (hidden_size, hidden_size)^T -> (batch*seq_len, hidden_size)
    Tensor y_pre_flat = y_pre_transposed.view({batch * seq_len, hidden_size});
    Tensor y_flat({batch * seq_len, hidden_size}, device_id_);
    tensor_ops::matmul_transposed(y_pre_flat, out_proj_weight_, y_flat, stream);
    
    // Add bias if present
    if (USE_CONV_BIAS && out_proj_bias_.size() > 0) {
        int total = static_cast<int>(batch * seq_len * hidden_size);
        add_bias_kernel<<<(total + BLOCK - 1) / BLOCK, BLOCK, 0, stream>>>(y_flat.data(),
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
DecoderLayer::DecoderLayer(int layer_idx, bool is_attention_layer, int device_id)
    : device_id_(device_id), layer_idx_(layer_idx), is_attention_layer_(is_attention_layer) {
    
    // Load normalization layers
    std::stringstream ss_norm1, ss_norm2;
    ss_norm1 << "layers." << layer_idx << ".operator_norm.weight";
    ss_norm2 << "layers." << layer_idx << ".ffn_norm.weight";
    
    input_layernorm_ = std::make_unique<RMSNorm>(ss_norm1.str(), device_id_);
    post_attention_layernorm_ = std::make_unique<RMSNorm>(ss_norm2.str(), device_id_);
    
    // Load attention or conv
    if (is_attention_layer) {
        self_attn_ = std::make_unique<Attention>(layer_idx, device_id_);
    } else {
        short_conv_ = std::make_unique<ShortConv>(layer_idx, device_id_);
    }
    
    // Load MoE block (only for layers >= num_dense_layers, first layers are dense)
    if (static_cast<size_t>(layer_idx) >= NUM_DENSE_LAYERS) {
        moe_block_ = std::make_unique<SparseMoeBlock>(layer_idx, device_id_);
    } else {
        // Dense layer - load simple MLP
        std::stringstream ss_w1, ss_w2, ss_w3;
        ss_w1 << "layers." << layer_idx << ".feed_forward.w1.weight";
        ss_w2 << "layers." << layer_idx << ".feed_forward.w2.weight";
        ss_w3 << "layers." << layer_idx << ".feed_forward.w3.weight";
        dense_mlp_ = std::make_unique<MLP>(ss_w1.str(), ss_w2.str(), ss_w3.str(), device_id_);
    }
}

void DecoderLayer::forward(const Tensor& x, const Tensor& cos, const Tensor& sin,
                          const Tensor* attention_mask, Tensor& output, cudaStream_t stream) {
    CHECK_CUDA(cudaSetDevice(device_id_));
    (void)attention_mask;
    // Input norm
    Tensor normed_input(x.shape(), device_id_);
    input_layernorm_->forward(x, normed_input, stream);
    
    // Attention or Conv
    Tensor attn_output(x.shape(), device_id_);
    if (is_attention_layer_) {
        self_attn_->forward(normed_input, cos, sin, attention_mask, attn_output, stream);
    } else {
        short_conv_->forward(normed_input, attn_output, stream);
    }
    
    // Residual connection
    Tensor hidden_states(x.shape(), device_id_);
    tensor_ops::add(x, attn_output, hidden_states, stream);
    
    // Post attention norm
    Tensor normed_hidden(x.shape(), device_id_);
    post_attention_layernorm_->forward(hidden_states, normed_hidden, stream);
    
    // MoE block or dense MLP
    Tensor ffn_output;
    if (moe_block_) {
        // MoE layer (layers >= 2)
        Tensor router_logits;
        moe_block_->forward(normed_hidden, ffn_output, router_logits, stream);
    } else {
        // Dense layer (layers 0-1)
        dense_mlp_->forward(normed_hidden, ffn_output, stream);
    }
    
    // Residual connection
    tensor_ops::add(hidden_states, ffn_output, output, stream);
}

// ============================================================================
// LFM2Model Implementation - Complete model
// ============================================================================

LFM2Model::LFM2Model(const std::string& model_file, int mpi_rank) {
    mpi_rank_ = mpi_rank;
    if (mpi_rank_ == 0) {
        std::cout << "Loading LFM2-8B-A1B model from " << model_file << std::endl;
    }
    g_model_loader = std::make_unique<ModelLoader>(model_file);

    stage_devices_ = {0, 1, 2, 3};
    initialize_streams();
    load_embeddings();
    load_layers();
    load_output_layers();

    for (int s = 0; s < kNumStages; ++s) {
        rotary_embeds_[s] = std::make_unique<RotaryEmbedding>(stage_devices_[s]);
    }

    if (mpi_rank_ == 0) {
        std::cout << "Model loaded successfully!" << std::endl;
    }
}

LFM2Model::~LFM2Model() {
    for (int s = 0; s < kNumStages; ++s) {
        CHECK_CUDA(cudaSetDevice(stage_devices_[s]));
        if (stage_streams_[s]) {
            CHECK_CUDA(cudaStreamDestroy(stage_streams_[s]));
        }
        if (stage_events_[s]) {
            CHECK_CUDA(cudaEventDestroy(stage_events_[s]));
        }
    }
}

void LFM2Model::initialize_streams() {
    for (int s = 0; s < kNumStages; ++s) {
        CHECK_CUDA(cudaSetDevice(stage_devices_[s]));
        CHECK_CUDA(cudaStreamCreateWithFlags(&stage_streams_[s], cudaStreamNonBlocking));
        CHECK_CUDA(cudaEventCreateWithFlags(&stage_events_[s], cudaEventDisableTiming));
        for (int t = 0; t < kNumStages; ++t) {
            if (s == t) continue;
            int can_access = 0;
            CHECK_CUDA(cudaDeviceCanAccessPeer(&can_access, stage_devices_[s], stage_devices_[t]));
            if (can_access) {
                cudaError_t err = cudaDeviceEnablePeerAccess(stage_devices_[t], 0);
                if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
                    CHECK_CUDA(err);
                } else if (err == cudaErrorPeerAccessAlreadyEnabled) {
                    cudaGetLastError();
                }
            }
        }
    }
}

void LFM2Model::load_embeddings() {
    if (mpi_rank_ == 0) {
        std::cout << "Loading embeddings..." << std::endl;
    }
    embed_tokens_ = Tensor::load_from_file("embed_tokens.weight", stage_devices_[0]);
    if (mpi_rank_ == 0) {
        std::cout << "  Embeddings shape: " << embed_tokens_.size(0) << " x " << embed_tokens_.size(1) << std::endl;
    }
}
void LFM2Model::load_layers() {
    if (mpi_rank_ == 0) {
        std::cout << "Loading " << NUM_HIDDEN_LAYERS << " decoder layers..." << std::endl;
    }
    
    layers_.reserve(NUM_HIDDEN_LAYERS);
    for (int i = 0; i < (int)NUM_HIDDEN_LAYERS; i++) {
        bool is_attention = (LAYER_TYPES[i] == 0);
        int stage = layer_to_stage(i);
        int device_id = stage_devices_[stage];
        if (mpi_rank_ == 0) {
            std::cout << "  Layer " << i << ": " << (is_attention ? "Attention" : "Conv")
                      << " on device " << device_id << std::endl;
        }
        layers_.push_back(std::make_unique<DecoderLayer>(i, is_attention, device_id));
    }
}

void LFM2Model::load_output_layers() {
    if (mpi_rank_ == 0) {
        std::cout << "Loading output layers..." << std::endl;
    }
    
    int last_device = stage_devices_[kNumStages - 1];
    norm_ = std::make_unique<RMSNorm>("embedding_norm.weight", last_device);
    
    if (g_model_loader->has_tensor("lm_head.weight")) {
        lm_head_ = Tensor::load_from_file("lm_head.weight", last_device);
    } else {
        lm_head_ = embed_tokens_.to(last_device);
        if(mpi_rank_ == 0) {
            std::cout << "  Using tied weights for LM head" << std::endl;
        }
        CHECK_CUDA(cudaSetDevice(last_device));
        CHECK_CUDA(cudaStreamSynchronize(0));
    }
}

void LFM2Model::forward(const int* input_ids_host,
                        float* output_host,
                        int num_samples, size_t seq_len) {

}

void LFM2Model::forward(const std::vector<int>& input_ids, Tensor& logits) {
    size_t batch = 1;
    size_t seq_len = input_ids.size();

    std::array<Tensor, kNumStages> cos;
    std::array<Tensor, kNumStages> sin;
    for (int s = 0; s < kNumStages; ++s) {
        cos[s] = Tensor({seq_len, HEAD_DIM}, stage_devices_[s]);
        sin[s] = Tensor({seq_len, HEAD_DIM}, stage_devices_[s]);
        rotary_embeds_[s]->forward(seq_len, cos[s], sin[s], stage_streams_[s]);
    }
    
    CHECK_CUDA(cudaSetDevice(stage_devices_[0]));
    Tensor hidden_states({batch, seq_len, HIDDEN_SIZE}, stage_devices_[0]);
    int* ids_dev = nullptr;
    CHECK_CUDA(cudaMalloc(&ids_dev, seq_len * sizeof(int)));
    CHECK_CUDA(cudaMemcpyAsync(ids_dev, input_ids.data(), seq_len * sizeof(int),
                               cudaMemcpyHostToDevice, stage_streams_[0]));
    int total_embed = static_cast<int>(seq_len * HIDDEN_SIZE);
    embedding_lookup_kernel<<<(total_embed + BLOCK - 1) / BLOCK, BLOCK, 0, stage_streams_[0]>>>(
        ids_dev, embed_tokens_.data(), hidden_states.data(),
        static_cast<int>(seq_len), static_cast<int>(HIDDEN_SIZE));
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaFree(ids_dev));
    
    Tensor current = std::move(hidden_states);
    for (int stage = 0; stage < kNumStages; ++stage) {
        cudaStream_t stream = stage_streams_[stage];
        int device_id = stage_devices_[stage];
        CHECK_CUDA(cudaSetDevice(device_id));
        if (stage > 0) {
            CHECK_CUDA(cudaStreamWaitEvent(stream, stage_events_[stage - 1], 0));
        }

        size_t start_layer = static_cast<size_t>(stage) * kLayersPerStage;
        size_t end_layer = (stage == kNumStages - 1)
                               ? NUM_HIDDEN_LAYERS
                               : start_layer + kLayersPerStage;

        Tensor stage_output = std::move(current);
        for (size_t i = start_layer; i < end_layer; ++i) {
            Tensor tmp(stage_output.shape(), device_id);
            layers_[i]->forward(stage_output, cos[stage], sin[stage], nullptr, tmp, stream);
            stage_output = std::move(tmp);
        }

        CHECK_CUDA(cudaEventRecord(stage_events_[stage], stream));

        if (stage < kNumStages - 1) {
            Tensor next(stage_output.shape(), stage_devices_[stage + 1]);
            CHECK_CUDA(cudaStreamWaitEvent(stage_streams_[stage + 1], stage_events_[stage], 0));
            tensor_copy_peer(next, stage_output, stage_streams_[stage + 1]);
            current = std::move(next);
        } else {
            Tensor normed_output({batch, seq_len, HIDDEN_SIZE}, device_id);
            norm_->forward(stage_output, normed_output, stream);

            Tensor last_hidden({batch, 1, HIDDEN_SIZE}, device_id);
            const float* last_ptr = normed_output.data() + (seq_len - 1) * HIDDEN_SIZE;
            CHECK_CUDA(cudaMemcpyAsync(last_hidden.data(), last_ptr, HIDDEN_SIZE * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
            Tensor last_hidden_flat = last_hidden.view({batch, HIDDEN_SIZE});
            logits = Tensor({batch, VOCAB_SIZE}, device_id);
            tensor_ops::matmul_transposed(last_hidden_flat, lm_head_, logits, stream);
            current = std::move(stage_output);
        }
    }

    CHECK_CUDA(cudaSetDevice(stage_devices_[kNumStages - 1]));
    CHECK_CUDA(cudaStreamSynchronize(stage_streams_[kNumStages - 1]));
}
