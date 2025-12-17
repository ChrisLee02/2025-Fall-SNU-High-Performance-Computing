#pragma once

#include "tensor.h"
#include "layer.h"
#include "config.h"
#include "model_loader.h"
#include <vector>
#include <memory>
#include <string>
#include <array>

// Global model loader (defined in model.cu)
extern std::unique_ptr<ModelLoader> g_model_loader;

// Maximum capacities used for persistent buffers
constexpr int MAX_SAMPLES = 256;
constexpr int MAX_BATCH_SIZE = 128;
constexpr int MAX_SEQ_LEN = 16;
constexpr int MAX_TOKENS = MAX_BATCH_SIZE * MAX_SEQ_LEN; // 512

class LFM2Model {
public:
    LFM2Model(const std::string& model_file, int mpi_rank);
    ~LFM2Model();
    
    // Forward pass
    void forward(const int* input_ids_host, float* output_host, int num_samples, size_t seq_len);
    
private:
    static constexpr int kNumStages = 4;
    static constexpr int kLayersPerStage = NUM_HIDDEN_LAYERS / kNumStages;
    static constexpr int kMicrobatchSize = 32;
    static constexpr int kMaxMicrobatches = MAX_SAMPLES / kMicrobatchSize;

    std::array<int, kNumStages> stage_devices_;
    std::array<cudaStream_t, kNumStages> stage_streams_{};
    std::array<cudaEvent_t, kNumStages> stage_events_{};

    // mpi_rank
    int mpi_rank_;
    
    // Embeddings
    Tensor embed_tokens_;
    
    // Decoder layers
    std::vector<std::unique_ptr<DecoderLayer>> layers_;
    
    // Final norm
    std::unique_ptr<RMSNorm> norm_;
    
    // LM head (output projection)
    Tensor lm_head_;
    
    // RoPE
    std::array<std::unique_ptr<RotaryEmbedding>, kNumStages> rotary_embeds_;

    // Persistent stage buffers
    std::array<scalar_t*, kNumStages> cos_buf_{};
    std::array<scalar_t*, kNumStages> sin_buf_{};
    std::array<std::array<std::array<scalar_t*, 2>, kNumStages>, kMaxMicrobatches> stage_hidden_bufs_{};
    std::array<std::array<scalar_t*, kNumStages>, kMaxMicrobatches> stage_mask_bufs_{};
    std::array<scalar_t*, kMaxMicrobatches> logits_bufs_{};
    std::array<float*, kMaxMicrobatches> logits_fp32_bufs_{};
    int* ids_dev_ = nullptr;
    
    // Helper functions
    void load_embeddings();
    void load_layers();
    void load_output_layers();
    int layer_to_stage(int layer_idx) const { return layer_idx / kLayersPerStage; }
    void initialize_streams();
    void allocate_persistent_buffers();
    void free_persistent_buffers();
};
