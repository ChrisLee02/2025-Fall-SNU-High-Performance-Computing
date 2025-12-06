#pragma once

#include "tensor.h"
#include "config.h"
#include <vector>
#include <memory>
#include <cuda_runtime.h>

// RMSNorm Layer
class RMSNorm {
public:
    RMSNorm(const std::string& weight_file, int device_id);
    void forward(const Tensor& x, Tensor& y, cudaStream_t stream);
    
private:
    int device_id_;
    Tensor weight_;
};

// Rotary Position Embedding
class RotaryEmbedding {
public:
    RotaryEmbedding(int device_id);
    void forward(size_t seq_len, Tensor& cos, Tensor& sin, cudaStream_t stream);
    
private:
    int device_id_;
    Tensor cos_cached_;
    Tensor sin_cached_;
    size_t max_seq_len_;
};

// MLP Layer (Feed-Forward Network)
class MLP {
public:
    MLP(const std::string& w1_file, const std::string& w2_file, const std::string& w3_file, int device_id);
    void forward(const Tensor& x, Tensor& y, cudaStream_t stream);
    
    const Tensor& w1() const { return w1_; }
    const Tensor& w2() const { return w2_; }
    const Tensor& w3() const { return w3_; }
    
private:
    int device_id_;
    Tensor w1_;  // up projection
    Tensor w3_;  // gate projection
    Tensor w2_;  // down projection
};

// Sparse MoE Block
class SparseMoeBlock {
public:
    SparseMoeBlock(int layer_idx, int device_id);
    ~SparseMoeBlock();
    void forward(const Tensor& x, Tensor& y, Tensor& router_logits, cudaStream_t stream);
    
private:
    void ensure_topk_capacity(size_t num_tokens, cudaStream_t stream);
    void ensure_gate_capacity(size_t topk_total, size_t expert_hidden_size, cudaStream_t stream);

    int device_id_;
    Tensor gate_;  // router
    std::vector<MLP> experts_;
    Tensor expert_bias_;  // optional
    float** w1_ptrs_ = nullptr;
    float** w2_ptrs_ = nullptr;
    float** w3_ptrs_ = nullptr;
    int* topk_idx_buf_ = nullptr;
    float* topk_weight_buf_ = nullptr;
    float* gate_out_buf_ = nullptr;
    size_t topk_capacity_ = 0;
    size_t gate_capacity_ = 0;
};

// Multi-Head Attention
class Attention {
public:
    Attention(int layer_idx, int device_id);
    void forward(const Tensor& x, const Tensor& cos, const Tensor& sin,
                 const Tensor* attention_mask, Tensor& output, cudaStream_t stream);
    
private:
    int device_id_;
    Tensor q_proj_;
    Tensor k_proj_;
    Tensor v_proj_;
    Tensor o_proj_;
    std::unique_ptr<RMSNorm> q_layernorm_;
    std::unique_ptr<RMSNorm> k_layernorm_;
    int layer_idx_;
};

// Short Convolution (Mamba-style)
class ShortConv {
public:
    ShortConv(int layer_idx, int device_id);
    void forward(const Tensor& x, Tensor& y, cudaStream_t stream);
    
private:
    int device_id_;
    Tensor conv_weight_;
    Tensor conv_bias_;
    Tensor in_proj_weight_;
    Tensor in_proj_bias_;
    Tensor out_proj_weight_;
    Tensor out_proj_bias_;
    int layer_idx_;
};

// Decoder Layer
class DecoderLayer {
public:
    DecoderLayer(int layer_idx, bool is_attention_layer, int device_id);
    void forward(const Tensor& x, const Tensor& cos, const Tensor& sin,
                 const Tensor* attention_mask, Tensor& output, cudaStream_t stream);
    
    bool is_attention_layer() const { return is_attention_layer_; }
    int device_id() const { return device_id_; }
    
private:
    int device_id_;
    int layer_idx_;
    bool is_attention_layer_;
    
    // Components
    std::unique_ptr<RMSNorm> input_layernorm_;
    std::unique_ptr<RMSNorm> post_attention_layernorm_;
    
    // Either attention or conv
    std::unique_ptr<Attention> self_attn_;
    std::unique_ptr<ShortConv> short_conv_;
    
    // Either MoE block (layers >= 2) or dense MLP (layers 0-1)
    std::unique_ptr<SparseMoeBlock> moe_block_;
    std::unique_ptr<MLP> dense_mlp_;
};
