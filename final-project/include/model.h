#pragma once

#include "tensor.h"
#include "layer.h"
#include "config.h"
#include "model_loader.h"
#include <vector>
#include <memory>
#include <string>

extern std::unique_ptr<ModelLoader> g_model_loader;

class LFM2Model {
public:
    LFM2Model(const std::string& model_file);
    void forward(const std::vector<int>& all_input_ids, int batch_size, int seq_len, Tensor& logits);
    
private:
    std::unique_ptr<ModelLoader> loader_;
    
    // Multi-GPU Resources [gpu_id][layer_idx]
    std::vector<std::unique_ptr<DecoderLayer>> gpu_layers_[4];
    
    // Rank 0 Resources
    Tensor gpu_embed_tokens_[4];
    std::unique_ptr<RotaryEmbedding> gpu_rotary_emb_[4];
    
    // Rank 3 Resources
    std::unique_ptr<RMSNorm> gpu_norm_[4];
    Tensor gpu_lm_head_[4];
    
    void load_model_pipeline();
};