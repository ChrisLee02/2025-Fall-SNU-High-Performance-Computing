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
    ~RMSNorm();
    void forward(const Tensor& x, Tensor& y, cudaStream_t stream);
    
private:
    int device_id_;
    float* weight_fp32_ = nullptr;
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
    MLP(const std::string& w1_file, const std::string& w2_file, const std::string& w3_file,
        int device_id, bool allocate_buffers = true);
    ~MLP();
    void forward(const Tensor& x, Tensor& y, cudaStream_t stream);
    
    const Tensor& w1() const { return w1_; }
    const Tensor& w2() const { return w2_; }
    const Tensor& w3() const { return w3_; }
    
private:
    int device_id_;
    bool allocate_buffers_;
    Tensor w1_;  // up projection
    Tensor w3_;  // gate projection
    Tensor w2_;  // down projection
    scalar_t* gate_buf_ = nullptr;
    scalar_t* gate_silu_buf_ = nullptr;
    scalar_t* up_buf_ = nullptr;
    scalar_t* hidden_buf_ = nullptr;
    scalar_t* y_flat_buf_ = nullptr;
};

// Sparse MoE Block
class SparseMoeBlock {
public:
    SparseMoeBlock(int layer_idx, int device_id);
    ~SparseMoeBlock();
    void forward(const Tensor& x, Tensor& y, Tensor& router_logits, cudaStream_t stream);
    
private:
    int device_id_;
    Tensor gate_;  // router
    std::vector<MLP> experts_;
    Tensor expert_bias_;  // optional
    scalar_t** w1_ptrs_ = nullptr;
    scalar_t** w2_ptrs_ = nullptr;
    scalar_t** w3_ptrs_ = nullptr;
    float* router_logits_buf_ = nullptr;
    int* topk_idx_buf_ = nullptr;
    float* topk_weight_buf_ = nullptr;
    int* expert_counts_ = nullptr;
    int* expert_offsets_ = nullptr;
    int* expert_cursors_ = nullptr;
    int* sorted_tok_k_ = nullptr;
    int* pos_of_tok_k_ = nullptr;
    scalar_t* x_routed_buf_ = nullptr;
    scalar_t* gate_buf_ = nullptr;
    scalar_t* up_buf_ = nullptr;
    scalar_t* gate_silu_buf_ = nullptr;
    scalar_t* hidden_buf_ = nullptr;
    scalar_t* y_routed_buf_ = nullptr;
    scalar_t* gate_out_buf_ = nullptr;
    scalar_t* y_flat_buf_ = nullptr;
};

// Multi-Head Attention
class Attention {
public:
    Attention(int layer_idx, int device_id);
    ~Attention();
    void forward(const Tensor& x, const Tensor& cos, const Tensor& sin,
                 const Tensor* attention_mask, Tensor& output, cudaStream_t stream);
    
private:
    int device_id_;
    Tensor qkv_proj_;
    Tensor o_proj_;
    std::unique_ptr<RMSNorm> q_layernorm_;
    std::unique_ptr<RMSNorm> k_layernorm_;
    int layer_idx_;
    scalar_t* qkv_proj_out_buf_ = nullptr;
    scalar_t* q_proj_out_buf_ = nullptr;
    scalar_t* k_proj_out_buf_ = nullptr;
    scalar_t* v_proj_out_buf_ = nullptr;
    scalar_t* q_normed_buf_ = nullptr;
    scalar_t* k_normed_buf_ = nullptr;
    scalar_t* q_buf_ = nullptr;
    scalar_t* k_buf_ = nullptr;
    scalar_t* v_buf_ = nullptr;
    scalar_t* k_repeated_buf_ = nullptr;
    scalar_t* v_repeated_buf_ = nullptr;
    float* scores_buf_ = nullptr;
    float* attn_weights_buf_ = nullptr;
    scalar_t* attn_output_buf_ = nullptr;
    scalar_t* attn_transposed_buf_ = nullptr;
    scalar_t* output_flat_buf_ = nullptr;
};

// Short Convolution (Mamba-style)
class ShortConv {
public:
    ShortConv(int layer_idx, int device_id);
    ~ShortConv();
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
    scalar_t* in_proj_out_buf_ = nullptr;
    scalar_t* B_buf_ = nullptr;
    scalar_t* C_buf_ = nullptr;
    scalar_t* x_gate_buf_ = nullptr;
    scalar_t* Bx_buf_ = nullptr;
    scalar_t* conv_out_buf_ = nullptr;
    scalar_t* y_pre_buf_ = nullptr;
    scalar_t* y_pre_transposed_buf_ = nullptr;
    scalar_t* y_flat_buf_ = nullptr;
};

// Decoder Layer
class DecoderLayer {
public:
    DecoderLayer(int layer_idx, bool is_attention_layer, int device_id);
    ~DecoderLayer();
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
    scalar_t* normed_input_buf_ = nullptr;
    scalar_t* attn_output_buf_ = nullptr;
    scalar_t* hidden_states_buf_ = nullptr;
    scalar_t* normed_hidden_buf_ = nullptr;
    scalar_t* ffn_output_buf_ = nullptr;
    scalar_t* router_logits_buf_ = nullptr;
};
