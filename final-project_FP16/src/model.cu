#include "model.h"
#include "model_loader.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <random>
#include <cstring>
#include <cstdlib>
#include <cfloat>
#include <vector>
#include <mpi.h>
#include <cuda_runtime.h>

namespace {

constexpr int BLOCK = 256;
constexpr int TILE_SIZE = 64;
constexpr int MICRO_TILE_M = 8;
constexpr int MICRO_TILE_N = 4;
constexpr int THREADS_PER_BLOCK_Y = (TILE_SIZE / MICRO_TILE_M);
constexpr int THREADS_PER_BLOCK_X = (TILE_SIZE / MICRO_TILE_N);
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

__global__ void qk_matmul_kernel(const float* q, const float* k, float* scores,
                                 int batch_heads, int seq_len, int head_dim) {
    // Grid: (seq_len, seq_len, batch_heads)
    int col = blockIdx.x;
    int row = blockIdx.y;
    int bh = blockIdx.z;
    int tid = threadIdx.x;
    size_t q_base = ((size_t)bh * seq_len + row) * head_dim;
    size_t k_base = ((size_t)bh * seq_len + col) * head_dim;
    float sum = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        sum += q[q_base + d] * k[k_base + d];
    }
    __shared__ float shmem[256];
    shmem[tid] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shmem[tid] += shmem[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        size_t out_idx = ((size_t)bh * seq_len + row) * seq_len + col;
        scores[out_idx] = shmem[0];
    }
}

__global__ void apply_attention_mask_kernel(float* scores, const float* attn_mask,
                                            int batch, int heads, int seq_len,
                                            bool has_mask) {
    int col = blockIdx.x;
    int row = blockIdx.y;
    int bh = blockIdx.z;
    int b = bh / heads;
    if (b >= batch) return;
    size_t idx = ((size_t)bh * seq_len + row) * seq_len + col;
    float v = scores[idx];
    if (col > row) {
        v = -INFINITY;
    }
    if (has_mask && attn_mask) {
        float m = attn_mask[b * seq_len + col];
        if (m <= 0.0f) v = -INFINITY;
    }
    scores[idx] = v;
}

__global__ void attn_value_matmul_kernel(const float* attn, const float* v,
                                         float* out, int batch_heads,
                                         int seq_len, int head_dim) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= head_dim) return;
    int row = blockIdx.y;
    int bh = blockIdx.z;
    size_t out_idx = ((size_t)bh * seq_len + row) * head_dim + d;
    float sum = 0.0f;
    for (int col = 0; col < seq_len; ++col) {
        size_t attn_idx = ((size_t)bh * seq_len + row) * seq_len + col;
        size_t v_idx = ((size_t)bh * seq_len + col) * head_dim + d;
        sum += attn[attn_idx] * v[v_idx];
    }
    out[out_idx] = sum;
}

__global__ void build_attention_mask_kernel(const int* ids, float* mask,
                                            int batch, int seq_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * seq_len;
    if (idx >= total) return;
    int tok = ids[idx];
    mask[idx] = (tok == 0) ? 0.0f : 1.0f;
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

__global__ void count_experts_kernel(const int* topk_idx,
                                     int topk_total,
                                     int* expert_counts,
                                     int num_experts) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= topk_total) return;
    int e = topk_idx[idx];
    if (e >= 0 && e < num_experts) {
        atomicAdd(&expert_counts[e], 1);
    }
}

__global__ void exclusive_scan_64_kernel(const int* counts,
                                         int* offsets) {
    __shared__ int sh_counts[NUM_EXPERTS];
    int tid = threadIdx.x;
    if (tid < NUM_EXPERTS) {
        sh_counts[tid] = counts[tid];
    }
    __syncthreads();
    if (tid == 0) {
        int sum = 0;
        offsets[0] = 0;
        for (int i = 0; i < NUM_EXPERTS; ++i) {
            sum += sh_counts[i];
            offsets[i + 1] = sum;
        }
    }
}

__global__ void bucket_fill_kernel(const int* topk_idx,
                                   int topk_total,
                                   const int* expert_offsets,
                                   int* expert_cursors,
                                   int* sorted_tok_k,
                                   int* pos_of_tok_k,
                                   int num_experts) {
    int tok_k = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok_k >= topk_total) return;
    int e = topk_idx[tok_k];
    if (e < 0 || e >= num_experts) return;
    int cursor = atomicAdd(&expert_cursors[e], 1);
    int p = expert_offsets[e] + cursor;
    sorted_tok_k[p] = tok_k;
    pos_of_tok_k[tok_k] = p;
}

__global__ void gather_x_routed_kernel(const float* x_flat,
                                       const int* sorted_tok_k,
                                       float* x_routed,
                                       int topk_total,
                                       int hidden_size,
                                       int num_experts_per_tok,
                                       int num_tokens) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = topk_total * hidden_size;
    if (idx >= total) return;
    int h = idx % hidden_size;
    int p = idx / hidden_size;
    int tok_k = sorted_tok_k[p];
    int token = tok_k / num_experts_per_tok;
    if (token >= num_tokens) return;
    x_routed[p * hidden_size + h] = x_flat[token * hidden_size + h];
}

__global__ void scatter_reduce_kernel(
    const float* y_routed,
    const int* pos_of_tok_k,
    const float* topk_weight,
    float* y_flat,
    int num_tokens,
    int hidden_size,
    int num_experts_per_tok)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_tokens * hidden_size;
    if (idx >= total) return;

    int h = idx % hidden_size;
    int token = idx / hidden_size;

    float acc = 0.0f;
    int base = token * num_experts_per_tok;

#pragma unroll
    for (int k = 0; k < num_experts_per_tok; ++k) {
        int tok_k = base + k;
        int p = pos_of_tok_k[tok_k];
        acc += topk_weight[tok_k] * y_routed[p * hidden_size + h];
    }

    y_flat[token * hidden_size + h] = acc;
}



__global__ void sgemm_BT_grouped_kernel(const float* __restrict__ A_packed,
                                        float** __restrict__ B_ptrs,
                                        float* __restrict__ C_packed,
                                        const int* __restrict__ expert_offsets,
                                        const int* __restrict__ expert_counts,
                                        int K, int N) {
    __shared__ float A_Tile[TILE_SIZE][TILE_SIZE];
    __shared__ float B_Tile[TILE_SIZE][TILE_SIZE];

    int expert = blockIdx.z;
    if (expert >= NUM_EXPERTS) return;
    int M_e = expert_counts[expert];
    if (M_e <= 0) return;

    const int block_global_row_base = blockIdx.y * TILE_SIZE;
    if (block_global_row_base >= M_e) return;

    const int block_global_col_base = blockIdx.x * TILE_SIZE;

    const int thread_tile_row_base = threadIdx.y * MICRO_TILE_M;
    const int thread_tile_col_base = threadIdx.x * MICRO_TILE_N;
    const int thread_global_row_base = block_global_row_base + thread_tile_row_base;
    const int thread_global_col_base = block_global_col_base + thread_tile_col_base;

    int base = expert_offsets[expert];
    const float* A = A_packed + static_cast<size_t>(base) * K;
    float* C = C_packed + static_cast<size_t>(base) * N;
    const float* B = B_ptrs[expert];

    float accum[MICRO_TILE_M][MICRO_TILE_N];
#pragma unroll
    for (int mi = 0; mi < MICRO_TILE_M; ++mi) {
#pragma unroll
        for (int ni = 0; ni < MICRO_TILE_N; ++ni) {
            accum[mi][ni] = 0.0f;
        }
    }

    const int K_tiled_num = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (int K_tile_idx = 0; K_tile_idx < K_tiled_num; ++K_tile_idx) {
        const int k_tile_base = K_tile_idx * TILE_SIZE;

        for (int mtile_row_offset = 0; mtile_row_offset < MICRO_TILE_M; ++mtile_row_offset) {
            for (int tile_vec_col = threadIdx.x * 4; tile_vec_col < TILE_SIZE; tile_vec_col += 4 * THREADS_PER_BLOCK_X) {
                int global_row = thread_global_row_base + mtile_row_offset;
                int tile_row = thread_tile_row_base + mtile_row_offset;
                int global_vec_col = k_tile_base + tile_vec_col;

                if (global_row < M_e && global_vec_col + 3 < K) {
                    const float4* srcA = reinterpret_cast<const float4*>(&A[global_row * K + global_vec_col]);
                    float4* dstA = reinterpret_cast<float4*>(&A_Tile[tile_row][tile_vec_col]);
                    *dstA = *srcA;
                } else {
#pragma unroll
                    for (int lane = 0; lane < 4; ++lane) {
                        int global_col = global_vec_col + lane;
                        int tile_col = tile_vec_col + lane;
                        A_Tile[tile_row][tile_col] = (global_row < M_e && global_col < K)
                                                         ? A[global_row * K + global_col]
                                                         : 0.0f;
                    }
                }
            }
        }

        for (int mtile_row_offset = 0; mtile_row_offset < MICRO_TILE_M; ++mtile_row_offset) {
            for (int tile_vec_col = threadIdx.x * 4; tile_vec_col < TILE_SIZE; tile_vec_col += 4 * THREADS_PER_BLOCK_X) {
                
                int tile_n_idx = thread_tile_row_base + mtile_row_offset;
                int tile_k_idx = tile_vec_col;

                int global_n_idx = block_global_col_base + tile_n_idx;
                int global_k_idx = k_tile_base + tile_k_idx;

                float4 val = {0.0f, 0.0f, 0.0f, 0.0f};

                if (global_n_idx < N && global_k_idx + 3 < K) {
                    val = *reinterpret_cast<const float4*>(&B[global_n_idx * K + global_k_idx]);
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int cur_k = global_k_idx + i;
                        if (global_n_idx < N && cur_k < K) {
                            reinterpret_cast<float*>(&val)[i] = B[global_n_idx * K + cur_k];
                        }
                    }
                }

                B_Tile[tile_k_idx + 0][tile_n_idx] = val.x;
                B_Tile[tile_k_idx + 1][tile_n_idx] = val.y;
                B_Tile[tile_k_idx + 2][tile_n_idx] = val.z;
                B_Tile[tile_k_idx + 3][tile_n_idx] = val.w;
            }
        }

        __syncthreads();

#pragma unroll
        for (int k = 0; k < TILE_SIZE; ++k) {
            float bFrag[MICRO_TILE_N];
#pragma unroll
            for (int ni = 0; ni < MICRO_TILE_N; ++ni) {
                bFrag[ni] = B_Tile[k][thread_tile_col_base + ni];
            }

#pragma unroll
            for (int mi = 0; mi < MICRO_TILE_M; ++mi) {
                float aVal = A_Tile[thread_tile_row_base + mi][k];
#pragma unroll
                for (int ni = 0; ni < MICRO_TILE_N; ++ni) {
                    accum[mi][ni] += aVal * bFrag[ni];
                }
            }
        }

        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < MICRO_TILE_M; ++mi) {
        int globalRow = thread_global_row_base + mi;
        if (globalRow >= M_e) continue;
#pragma unroll
        for (int ni = 0; ni < MICRO_TILE_N; ++ni) {
            int globalCol = thread_global_col_base + ni;
            if (globalCol < N) {
                C[globalRow * N + globalCol] = accum[mi][ni];
            }
        }
    }
}

__global__ void split_and_transpose_kernel(const float* __restrict__ in,
                                           float* __restrict__ b_out,
                                           float* __restrict__ c_out,
                                           float* __restrict__ gate_out,
                                           int batch, int seq_len, int hidden_size) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_elements = (size_t)batch * hidden_size * seq_len;
    if (idx >= total_elements) return;

    int s = idx % seq_len;
    int h = (idx / seq_len) % hidden_size;
    int b = idx / (seq_len * hidden_size);

    size_t row = (size_t)b * seq_len + s;
    size_t in_offset_base = row * (3 * hidden_size);

    b_out[idx]    = in[in_offset_base + h];
    c_out[idx]    = in[in_offset_base + h + hidden_size];
    gate_out[idx] = in[in_offset_base + h + 2 * hidden_size];
}

} // namespace

static inline void grouped_matmul_transposed(const float* A_packed,
                                             float** B_ptrs,
                                             float* C_packed,
                                             const int* expert_offsets,
                                             const int* expert_counts,
                                             int topk_total,
                                             int K,
                                             int N,
                                             cudaStream_t stream) {
    if (topk_total <= 0 || K <= 0 || N <= 0) return;
    dim3 blockDim(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y);
    dim3 gridDim((N + TILE_SIZE - 1) / TILE_SIZE,
                 (topk_total + TILE_SIZE - 1) / TILE_SIZE,
                 NUM_EXPERTS);
    sgemm_BT_grouped_kernel<<<gridDim, blockDim, 0, stream>>>(
        A_packed,
        B_ptrs,
        C_packed,
        expert_offsets,
        expert_counts,
        K,
        N);
    CHECK_CUDA(cudaGetLastError());
}

// Global model loader (definition)
std::unique_ptr<ModelLoader> g_model_loader;

// ============================================================================
// Large Block Implementations - Complex layers and modules
// ============================================================================

// MLP (Feed-Forward Network) implementation
MLP::MLP(const std::string& w1_file, const std::string& w2_file, const std::string& w3_file,
         int device_id, bool allocate_buffers)
    : device_id_(device_id), allocate_buffers_(allocate_buffers) {
    w1_ = Tensor::load_from_file(w1_file, device_id_);
    w2_ = Tensor::load_from_file(w2_file, device_id_);
    w3_ = Tensor::load_from_file(w3_file, device_id_);

    if (allocate_buffers_) {
        size_t gate_bytes = static_cast<size_t>(MAX_TOKENS) * INTERMEDIATE_SIZE * sizeof(float);
        size_t y_bytes = static_cast<size_t>(MAX_TOKENS) * HIDDEN_SIZE * sizeof(float);
        CHECK_CUDA(cudaSetDevice(device_id_));
        CHECK_CUDA(cudaMalloc(&gate_buf_, gate_bytes));
        CHECK_CUDA(cudaMalloc(&gate_silu_buf_, gate_bytes));
        CHECK_CUDA(cudaMalloc(&up_buf_, gate_bytes));
        CHECK_CUDA(cudaMalloc(&hidden_buf_, gate_bytes));
        CHECK_CUDA(cudaMalloc(&y_flat_buf_, y_bytes));
    }
}

MLP::~MLP() {
    CHECK_CUDA(cudaSetDevice(device_id_));
    if (gate_buf_) CHECK_CUDA(cudaFree(gate_buf_));
    if (gate_silu_buf_) CHECK_CUDA(cudaFree(gate_silu_buf_));
    if (up_buf_) CHECK_CUDA(cudaFree(up_buf_));
    if (hidden_buf_) CHECK_CUDA(cudaFree(hidden_buf_));
    if (y_flat_buf_) CHECK_CUDA(cudaFree(y_flat_buf_));
}

void MLP::forward(const Tensor& x, Tensor& y, cudaStream_t stream) {
    if (!allocate_buffers_) {
        printf("Error: MLP::forward called with allocate_buffers_ == false\n");
        exit(EXIT_FAILURE);
    }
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
    Tensor gate({batch * seq_len, intermediate_size}, gate_buf_, false, device_id_);
    tensor_ops::matmul_transposed(x_flat, w1_, gate, stream);
    Tensor gate_silu({batch * seq_len, intermediate_size}, gate_silu_buf_, false, device_id_);
    tensor_ops::silu(gate, gate_silu, stream);
    
    // up = x @ w3.T
    Tensor up({batch * seq_len, intermediate_size}, up_buf_, false, device_id_);
    tensor_ops::matmul_transposed(x_flat, w3_, up, stream);
    
    // hidden = gate_silu * up
    Tensor hidden({batch * seq_len, intermediate_size}, hidden_buf_, false, device_id_);
    tensor_ops::mul(gate_silu, up, hidden, stream);
    
    // y = hidden @ w2.T
    Tensor y_flat({batch * seq_len, hidden_size}, y_flat_buf_, false, device_id_);
    tensor_ops::matmul_transposed(hidden, w2_, y_flat, stream);

    size_t total_elems = batch * seq_len * hidden_size;
    if (y.data() != y_flat.data()) {
        CHECK_CUDA(cudaMemcpyAsync(y.data(), y_flat.data(),
                                   total_elems * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
    }
    y.reshape({batch, seq_len, hidden_size});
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
        
        experts_.emplace_back(ss_w1.str(), ss_w2.str(), ss_w3.str(), device_id_, false);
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

    size_t tokens = MAX_TOKENS;
    size_t topk_cap = tokens * NUM_EXPERTS_PER_TOK;
    size_t router_bytes = tokens * NUM_EXPERTS * sizeof(float);
    size_t topk_idx_bytes = topk_cap * sizeof(int);
    size_t topk_weight_bytes = topk_cap * sizeof(float);
    size_t gate_bytes = topk_cap * MOE_INTERMEDIATE_SIZE * sizeof(float);
    size_t y_bytes = tokens * HIDDEN_SIZE * sizeof(float);
    size_t counts_bytes = NUM_EXPERTS * sizeof(int);
    size_t offsets_bytes = (NUM_EXPERTS + 1) * sizeof(int);
    size_t x_routed_bytes = topk_cap * HIDDEN_SIZE * sizeof(float);
    size_t moe_bytes = topk_cap * MOE_INTERMEDIATE_SIZE * sizeof(float);
    size_t y_routed_bytes = topk_cap * HIDDEN_SIZE * sizeof(float);
    CHECK_CUDA(cudaSetDevice(device_id_));
    CHECK_CUDA(cudaMalloc(&router_logits_buf_, router_bytes));
    CHECK_CUDA(cudaMalloc(&topk_idx_buf_, topk_idx_bytes));
    CHECK_CUDA(cudaMalloc(&topk_weight_buf_, topk_weight_bytes));
    CHECK_CUDA(cudaMalloc(&gate_out_buf_, gate_bytes));
    CHECK_CUDA(cudaMalloc(&y_flat_buf_, y_bytes));
    CHECK_CUDA(cudaMalloc(&expert_counts_, counts_bytes));
    CHECK_CUDA(cudaMalloc(&expert_offsets_, offsets_bytes));
    CHECK_CUDA(cudaMalloc(&expert_cursors_, counts_bytes));
    CHECK_CUDA(cudaMalloc(&sorted_tok_k_, topk_idx_bytes));
    CHECK_CUDA(cudaMalloc(&pos_of_tok_k_, topk_idx_bytes));
    CHECK_CUDA(cudaMalloc(&x_routed_buf_, x_routed_bytes));
    CHECK_CUDA(cudaMalloc(&gate_buf_, moe_bytes));
    CHECK_CUDA(cudaMalloc(&up_buf_, moe_bytes));
    CHECK_CUDA(cudaMalloc(&gate_silu_buf_, moe_bytes));
    CHECK_CUDA(cudaMalloc(&hidden_buf_, moe_bytes));
    CHECK_CUDA(cudaMalloc(&y_routed_buf_, y_routed_bytes));
}

SparseMoeBlock::~SparseMoeBlock() {
    CHECK_CUDA(cudaSetDevice(device_id_));
    if (w1_ptrs_) CHECK_CUDA(cudaFree(w1_ptrs_));
    if (w2_ptrs_) CHECK_CUDA(cudaFree(w2_ptrs_));
    if (w3_ptrs_) CHECK_CUDA(cudaFree(w3_ptrs_));
    if (router_logits_buf_) CHECK_CUDA(cudaFree(router_logits_buf_));
    if (topk_idx_buf_) CHECK_CUDA(cudaFree(topk_idx_buf_));
    if (topk_weight_buf_) CHECK_CUDA(cudaFree(topk_weight_buf_));
    if (expert_counts_) CHECK_CUDA(cudaFree(expert_counts_));
    if (expert_offsets_) CHECK_CUDA(cudaFree(expert_offsets_));
    if (expert_cursors_) CHECK_CUDA(cudaFree(expert_cursors_));
    if (sorted_tok_k_) CHECK_CUDA(cudaFree(sorted_tok_k_));
    if (pos_of_tok_k_) CHECK_CUDA(cudaFree(pos_of_tok_k_));
    if (x_routed_buf_) CHECK_CUDA(cudaFree(x_routed_buf_));
    if (gate_buf_) CHECK_CUDA(cudaFree(gate_buf_));
    if (up_buf_) CHECK_CUDA(cudaFree(up_buf_));
    if (gate_silu_buf_) CHECK_CUDA(cudaFree(gate_silu_buf_));
    if (hidden_buf_) CHECK_CUDA(cudaFree(hidden_buf_));
    if (y_routed_buf_) CHECK_CUDA(cudaFree(y_routed_buf_));
    if (gate_out_buf_) CHECK_CUDA(cudaFree(gate_out_buf_));
    if (y_flat_buf_) CHECK_CUDA(cudaFree(y_flat_buf_));
}

void SparseMoeBlock::forward(const Tensor& x, Tensor& y, Tensor& router_logits, cudaStream_t stream) {
    CHECK_CUDA(cudaSetDevice(device_id_));
    // x: (batch, seq_len, hidden_size)
    size_t batch = x.size(0);
    size_t seq_len = x.size(1);
    size_t hidden_size = x.size(2);
    
    int num_tokens = static_cast<int>(batch * seq_len);
   
    int topk_total = num_tokens * NUM_EXPERTS_PER_TOK;
    
    // Flatten
    Tensor x_flat = x.view({batch * seq_len, hidden_size});
    
    Tensor router_logits_view({batch * seq_len, NUM_EXPERTS}, router_logits_buf_, false, device_id_);
    tensor_ops::matmul_transposed(x_flat, gate_, router_logits_view, stream);

    route_topk_kernel<<<num_tokens, 1, 0, stream>>>(router_logits_view.data(),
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

    Tensor y_flat({batch * seq_len, hidden_size}, y_flat_buf_, false, device_id_);

    CHECK_CUDA(cudaMemsetAsync(y_flat_buf_, 0,
                                   static_cast<size_t>(num_tokens) * hidden_size * sizeof(float),
                                   stream));
    CHECK_CUDA(cudaMemsetAsync(expert_counts_, 0, NUM_EXPERTS * sizeof(int), stream));
    CHECK_CUDA(cudaMemsetAsync(expert_cursors_, 0, NUM_EXPERTS * sizeof(int), stream));

    int count_blocks = (topk_total + BLOCK - 1) / BLOCK;
    count_experts_kernel<<<count_blocks, BLOCK, 0, stream>>>(topk_idx_buf_, topk_total,
                                                                    expert_counts_, NUM_EXPERTS);
    CHECK_CUDA(cudaGetLastError());

    exclusive_scan_64_kernel<<<1, 64, 0, stream>>>(expert_counts_, expert_offsets_);
    CHECK_CUDA(cudaGetLastError());    

    int bucket_blocks = (topk_total + BLOCK - 1) / BLOCK;
    bucket_fill_kernel<<<bucket_blocks, BLOCK, 0, stream>>>(topk_idx_buf_, topk_total,
                                                                expert_offsets_,
                                                                expert_cursors_,
                                                                sorted_tok_k_,
                                                                pos_of_tok_k_,
                                                                NUM_EXPERTS);
    CHECK_CUDA(cudaGetLastError());

    int gather_blocks = static_cast<int>(((static_cast<size_t>(topk_total) * hidden_size) + BLOCK - 1) / BLOCK);
    gather_x_routed_kernel<<<gather_blocks, BLOCK, 0, stream>>>(
            x_flat.data(),
            sorted_tok_k_,
            x_routed_buf_,
            topk_total,
            static_cast<int>(hidden_size),
            NUM_EXPERTS_PER_TOK,
            num_tokens);
    CHECK_CUDA(cudaGetLastError());

    Tensor gate({static_cast<size_t>(topk_total), MOE_INTERMEDIATE_SIZE}, gate_buf_, false, device_id_);
    Tensor up({static_cast<size_t>(topk_total), MOE_INTERMEDIATE_SIZE}, up_buf_, false, device_id_);

    grouped_matmul_transposed(x_routed_buf_, w1_ptrs_, gate_buf_, expert_offsets_, expert_counts_,
                                  topk_total, static_cast<int>(hidden_size), MOE_INTERMEDIATE_SIZE, stream);
    grouped_matmul_transposed(x_routed_buf_, w3_ptrs_, up_buf_, expert_offsets_, expert_counts_,
                                  topk_total, static_cast<int>(hidden_size), MOE_INTERMEDIATE_SIZE, stream);

    Tensor gate_silu({static_cast<size_t>(topk_total), MOE_INTERMEDIATE_SIZE}, gate_silu_buf_, false, device_id_);
    tensor_ops::silu(gate, gate_silu, stream);

    Tensor hidden({static_cast<size_t>(topk_total), MOE_INTERMEDIATE_SIZE}, hidden_buf_, false, device_id_);
    tensor_ops::mul(gate_silu, up, hidden, stream);

    grouped_matmul_transposed(hidden_buf_, w2_ptrs_, y_routed_buf_, expert_offsets_, expert_counts_,
                                  topk_total, MOE_INTERMEDIATE_SIZE, static_cast<int>(hidden_size), stream);

    int scatter_blocks = ((size_t)num_tokens * hidden_size + BLOCK - 1) / BLOCK;
    scatter_reduce_kernel<<<scatter_blocks, BLOCK, 0, stream>>>(
        y_routed_buf_,
        pos_of_tok_k_,
        topk_weight_buf_,
        y_flat.data(),
        num_tokens,
        static_cast<int>(hidden_size),
        NUM_EXPERTS_PER_TOK);
    CHECK_CUDA(cudaGetLastError());
    

    if (y.data() != y_flat.data()) {
        CHECK_CUDA(cudaMemcpyAsync(y.data(), y_flat.data(),
                                   batch * seq_len * hidden_size * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
    }
    y.reshape({batch, seq_len, hidden_size});
    if (router_logits.data() != nullptr && router_logits.data() != router_logits_view.data()) {
        CHECK_CUDA(cudaMemcpyAsync(router_logits.data(), router_logits_view.data(),
                                   batch * seq_len * NUM_EXPERTS * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
    }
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

    size_t tokens = MAX_TOKENS;
    size_t qkv_full = tokens * NUM_ATTENTION_HEADS * HEAD_DIM;
    size_t kv_compact = tokens * NUM_KEY_VALUE_HEADS * HEAD_DIM;
    size_t scores_elems = MAX_BATCH_SIZE * NUM_ATTENTION_HEADS * MAX_SEQ_LEN * MAX_SEQ_LEN;
    size_t output_elems = tokens * HIDDEN_SIZE;
    CHECK_CUDA(cudaSetDevice(device_id_));
    CHECK_CUDA(cudaMalloc(&q_proj_out_buf_, qkv_full * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&k_proj_out_buf_, kv_compact * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&v_proj_out_buf_, kv_compact * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&q_normed_buf_, qkv_full * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&k_normed_buf_, kv_compact * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&q_buf_, qkv_full * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&k_buf_, kv_compact * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&v_buf_, kv_compact * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&k_repeated_buf_, qkv_full * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&v_repeated_buf_, qkv_full * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&scores_buf_, scores_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&attn_weights_buf_, scores_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&attn_output_buf_, qkv_full * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&attn_transposed_buf_, qkv_full * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&output_flat_buf_, output_elems * sizeof(float)));
}

Attention::~Attention() {
    CHECK_CUDA(cudaSetDevice(device_id_));
    if (q_proj_out_buf_) CHECK_CUDA(cudaFree(q_proj_out_buf_));
    if (k_proj_out_buf_) CHECK_CUDA(cudaFree(k_proj_out_buf_));
    if (v_proj_out_buf_) CHECK_CUDA(cudaFree(v_proj_out_buf_));
    if (q_normed_buf_) CHECK_CUDA(cudaFree(q_normed_buf_));
    if (k_normed_buf_) CHECK_CUDA(cudaFree(k_normed_buf_));
    if (q_buf_) CHECK_CUDA(cudaFree(q_buf_));
    if (k_buf_) CHECK_CUDA(cudaFree(k_buf_));
    if (v_buf_) CHECK_CUDA(cudaFree(v_buf_));
    if (k_repeated_buf_) CHECK_CUDA(cudaFree(k_repeated_buf_));
    if (v_repeated_buf_) CHECK_CUDA(cudaFree(v_repeated_buf_));
    if (scores_buf_) CHECK_CUDA(cudaFree(scores_buf_));
    if (attn_weights_buf_) CHECK_CUDA(cudaFree(attn_weights_buf_));
    if (attn_output_buf_) CHECK_CUDA(cudaFree(attn_output_buf_));
    if (attn_transposed_buf_) CHECK_CUDA(cudaFree(attn_transposed_buf_));
    if (output_flat_buf_) CHECK_CUDA(cudaFree(output_flat_buf_));
}

void Attention::forward(const Tensor& x, const Tensor& cos, const Tensor& sin,
                       const Tensor* attention_mask, Tensor& output, cudaStream_t stream) {
    CHECK_CUDA(cudaSetDevice(device_id_));
    // x: (batch, seq_len, hidden_size)
    size_t batch = x.size(0);
    size_t seq_len = x.size(1);
    size_t hidden_size = x.size(2);
    
    // Flatten
    Tensor x_flat = x.view({batch * seq_len, hidden_size});
    
    // Project Q, K, V
    Tensor q_proj_out({batch * seq_len, NUM_ATTENTION_HEADS * HEAD_DIM}, q_proj_out_buf_, false, device_id_);
    Tensor k_proj_out({batch * seq_len, NUM_KEY_VALUE_HEADS * HEAD_DIM}, k_proj_out_buf_, false, device_id_);
    Tensor v_proj_out({batch * seq_len, NUM_KEY_VALUE_HEADS * HEAD_DIM}, v_proj_out_buf_, false, device_id_);
    
    tensor_ops::matmul_transposed(x_flat, q_proj_, q_proj_out, stream);
    tensor_ops::matmul_transposed(x_flat, k_proj_, k_proj_out, stream);
    tensor_ops::matmul_transposed(x_flat, v_proj_, v_proj_out, stream);
    
    Tensor q_reshaped = q_proj_out.view({batch, seq_len, NUM_ATTENTION_HEADS, HEAD_DIM});
    Tensor k_reshaped = k_proj_out.view({batch, seq_len, NUM_KEY_VALUE_HEADS, HEAD_DIM});
    Tensor v_reshaped = v_proj_out.view({batch, seq_len, NUM_KEY_VALUE_HEADS, HEAD_DIM});

    Tensor q_normed({batch, seq_len, NUM_ATTENTION_HEADS, HEAD_DIM}, q_normed_buf_, false, device_id_);
    Tensor k_normed({batch, seq_len, NUM_KEY_VALUE_HEADS, HEAD_DIM}, k_normed_buf_, false, device_id_);
    q_layernorm_->forward(q_reshaped, q_normed, stream);
    k_layernorm_->forward(k_reshaped, k_normed, stream);

    Tensor q({batch, NUM_ATTENTION_HEADS, seq_len, HEAD_DIM}, q_buf_, false, device_id_);
    Tensor k({batch, NUM_KEY_VALUE_HEADS, seq_len, HEAD_DIM}, k_buf_, false, device_id_);
    Tensor v({batch, NUM_KEY_VALUE_HEADS, seq_len, HEAD_DIM}, v_buf_, false, device_id_);
    tensor_ops::transpose_bshd_to_bhsd(q_normed, q, stream);
    tensor_ops::transpose_bshd_to_bhsd(k_normed, k, stream);
    tensor_ops::transpose_bshd_to_bhsd(v_reshaped, v, stream);

    tensor_ops::apply_rotary_pos_emb(q, k, cos, sin, stream);

    Tensor k_repeated({batch, NUM_ATTENTION_HEADS, seq_len, HEAD_DIM}, k_repeated_buf_, false, device_id_);
    Tensor v_repeated({batch, NUM_ATTENTION_HEADS, seq_len, HEAD_DIM}, v_repeated_buf_, false, device_id_);
    tensor_ops::repeat_kv(k, NUM_KEY_VALUE_GROUPS, k_repeated, stream);
    tensor_ops::repeat_kv(v, NUM_KEY_VALUE_GROUPS, v_repeated, stream);

    float scale = 1.0f / std::sqrt((float)HEAD_DIM);
    int batch_heads = static_cast<int>(batch * NUM_ATTENTION_HEADS);
    Tensor scores({batch, NUM_ATTENTION_HEADS, seq_len, seq_len}, scores_buf_, false, device_id_);
    int qk_threads = static_cast<int>(std::min<size_t>(256, HEAD_DIM));
    dim3 grid_scores(seq_len, seq_len, batch_heads);
    size_t qk_shmem = static_cast<size_t>(qk_threads) * sizeof(float);
    qk_matmul_kernel<<<grid_scores, qk_threads, qk_shmem, stream>>>(
        q.data(), k_repeated.data(), scores.data(),
        batch_heads, static_cast<int>(seq_len), static_cast<int>(HEAD_DIM));
    CHECK_CUDA(cudaGetLastError());

    tensor_ops::mul_scalar(scores, scale, scores, stream);

    bool has_mask = (attention_mask != nullptr && attention_mask->data() != nullptr);
    if (has_mask || seq_len > 0) {
        apply_attention_mask_kernel<<<grid_scores, 1, 0, stream>>>(
            scores.data(),
            has_mask ? attention_mask->data() : nullptr,
            static_cast<int>(batch),
            static_cast<int>(NUM_ATTENTION_HEADS),
            static_cast<int>(seq_len),
            has_mask);
        CHECK_CUDA(cudaGetLastError());
    }

    Tensor attn_weights({batch, NUM_ATTENTION_HEADS, seq_len, seq_len}, attn_weights_buf_, false, device_id_);
    tensor_ops::softmax(scores, attn_weights, -1, stream);

    Tensor attn_output({batch, NUM_ATTENTION_HEADS, seq_len, HEAD_DIM}, attn_output_buf_, false, device_id_);
    int out_threads = static_cast<int>(std::min<size_t>(256, HEAD_DIM));
    dim3 grid_out((HEAD_DIM + out_threads - 1) / out_threads,
                  seq_len,
                  batch_heads);
    attn_value_matmul_kernel<<<grid_out, out_threads, 0, stream>>>(
        attn_weights.data(), v_repeated.data(), attn_output.data(),
        batch_heads, static_cast<int>(seq_len), static_cast<int>(HEAD_DIM));
    CHECK_CUDA(cudaGetLastError());

    Tensor attn_transposed({batch, seq_len, NUM_ATTENTION_HEADS, HEAD_DIM}, attn_transposed_buf_, false, device_id_);
    tensor_ops::transpose_bshd_to_bhsd(attn_output, attn_transposed, stream);
    Tensor attn_flat = attn_transposed.view({batch * seq_len, hidden_size});

    Tensor output_flat({batch * seq_len, hidden_size}, output_flat_buf_, false, device_id_);
    tensor_ops::matmul_transposed(attn_flat, o_proj_, output_flat, stream);
    if (output.data() != output_flat.data()) {
        CHECK_CUDA(cudaMemcpyAsync(output.data(), output_flat.data(),
                                   batch * seq_len * hidden_size * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
    }
    output.reshape({batch, seq_len, hidden_size});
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

    size_t tokens = MAX_TOKENS;
    size_t proj_out_elems = tokens * (3 * HIDDEN_SIZE);
    size_t channel_elems = tokens * HIDDEN_SIZE;
    CHECK_CUDA(cudaSetDevice(device_id_));
    CHECK_CUDA(cudaMalloc(&in_proj_out_buf_, proj_out_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&B_buf_, channel_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&C_buf_, channel_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&x_gate_buf_, channel_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&Bx_buf_, channel_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&conv_out_buf_, channel_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&y_pre_buf_, channel_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&y_pre_transposed_buf_, channel_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&y_flat_buf_, tokens * HIDDEN_SIZE * sizeof(float)));
}

ShortConv::~ShortConv() {
    CHECK_CUDA(cudaSetDevice(device_id_));
    if (in_proj_out_buf_) CHECK_CUDA(cudaFree(in_proj_out_buf_));
    if (B_buf_) CHECK_CUDA(cudaFree(B_buf_));
    if (C_buf_) CHECK_CUDA(cudaFree(C_buf_));
    if (x_gate_buf_) CHECK_CUDA(cudaFree(x_gate_buf_));
    if (Bx_buf_) CHECK_CUDA(cudaFree(Bx_buf_));
    if (conv_out_buf_) CHECK_CUDA(cudaFree(conv_out_buf_));
    if (y_pre_buf_) CHECK_CUDA(cudaFree(y_pre_buf_));
    if (y_pre_transposed_buf_) CHECK_CUDA(cudaFree(y_pre_transposed_buf_));
    if (y_flat_buf_) CHECK_CUDA(cudaFree(y_flat_buf_));
}

void ShortConv::forward(const Tensor& x, Tensor& y, cudaStream_t stream) {
    CHECK_CUDA(cudaSetDevice(device_id_));
    // x: (batch, seq_len, hidden_size)

    size_t batch = x.size(0);
    size_t seq_len = x.size(1);
    size_t hidden_size = x.size(2);
    
    // Flatten for matmul
    Tensor x_flat = x.view({batch * seq_len, hidden_size});
    
    // in_proj: (batch*seq_len, hidden_size) @ (3*hidden_size, hidden_size)^T -> (batch*seq_len, 3*hidden_size)
    Tensor in_proj_out({batch * seq_len, 3 * hidden_size}, in_proj_out_buf_, false, device_id_);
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
    
    Tensor B({batch, hidden_size, seq_len}, B_buf_, false, device_id_);
    Tensor C({batch, hidden_size, seq_len}, C_buf_, false, device_id_);
    Tensor x_gate({batch, hidden_size, seq_len}, x_gate_buf_, false, device_id_);

    size_t total_elems = batch * hidden_size * seq_len;
    int threads = 256;
    int blocks = static_cast<int>((total_elems + threads - 1) / threads);
    split_and_transpose_kernel<<<blocks, threads, 0, stream>>>(
        in_proj_out.data(),
        B.data(),
        C.data(),
        x_gate.data(),
        static_cast<int>(batch),
        static_cast<int>(seq_len),
        static_cast<int>(hidden_size));
    CHECK_CUDA(cudaGetLastError());

    // Bx = B * x_gate (element-wise)
    Tensor Bx({batch, hidden_size, seq_len}, Bx_buf_, false, device_id_);
    tensor_ops::mul(B, x_gate, Bx, stream);
    
    // Apply causal conv1d on Bx (expects: batch, channels, seq_len)
    Tensor conv_out({batch, hidden_size, seq_len}, conv_out_buf_, false, device_id_);
    tensor_ops::causal_conv1d(Bx, conv_weight_, USE_CONV_BIAS ? &conv_bias_ : nullptr, conv_out, stream);
    
    // y_pre = C * conv_out (element-wise)
    Tensor y_pre({batch, hidden_size, seq_len}, y_pre_buf_, false, device_id_);
    tensor_ops::mul(C, conv_out, y_pre, stream);
    
    Tensor y_pre_transposed({batch, seq_len, hidden_size}, y_pre_transposed_buf_, false, device_id_);
    tensor_ops::transpose_bsh_to_bhs(y_pre, y_pre_transposed, stream);
    
    // out_proj: (batch*seq_len, hidden_size) @ (hidden_size, hidden_size)^T -> (batch*seq_len, hidden_size)
    Tensor y_pre_flat = y_pre_transposed.view({batch * seq_len, hidden_size});
    Tensor y_flat({batch * seq_len, hidden_size}, y_flat_buf_, false, device_id_);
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
    if (y.data() != y_flat.data()) {
        CHECK_CUDA(cudaMemcpyAsync(y.data(), y_flat.data(),
                                   batch * seq_len * hidden_size * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
    }
    y.reshape({batch, seq_len, hidden_size});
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

    size_t hidden_bytes = static_cast<size_t>(MAX_TOKENS) * HIDDEN_SIZE * sizeof(float);
    size_t router_bytes = static_cast<size_t>(MAX_TOKENS) * NUM_EXPERTS * sizeof(float);
    CHECK_CUDA(cudaSetDevice(device_id_));
    CHECK_CUDA(cudaMalloc(&normed_input_buf_, hidden_bytes));
    CHECK_CUDA(cudaMalloc(&attn_output_buf_, hidden_bytes));
    CHECK_CUDA(cudaMalloc(&hidden_states_buf_, hidden_bytes));
    CHECK_CUDA(cudaMalloc(&normed_hidden_buf_, hidden_bytes));
    CHECK_CUDA(cudaMalloc(&ffn_output_buf_, hidden_bytes));
    CHECK_CUDA(cudaMalloc(&router_logits_buf_, router_bytes));
}

DecoderLayer::~DecoderLayer() {
    CHECK_CUDA(cudaSetDevice(device_id_));
    if (normed_input_buf_) CHECK_CUDA(cudaFree(normed_input_buf_));
    if (attn_output_buf_) CHECK_CUDA(cudaFree(attn_output_buf_));
    if (hidden_states_buf_) CHECK_CUDA(cudaFree(hidden_states_buf_));
    if (normed_hidden_buf_) CHECK_CUDA(cudaFree(normed_hidden_buf_));
    if (ffn_output_buf_) CHECK_CUDA(cudaFree(ffn_output_buf_));
    if (router_logits_buf_) CHECK_CUDA(cudaFree(router_logits_buf_));
}

void DecoderLayer::forward(const Tensor& x, const Tensor& cos, const Tensor& sin,
                          const Tensor* attention_mask, Tensor& output, cudaStream_t stream) {
    CHECK_CUDA(cudaSetDevice(device_id_));
    // Input norm
    Tensor normed_input(x.shape(), normed_input_buf_, false, device_id_);
    input_layernorm_->forward(x, normed_input, stream);
    
    // Attention or Conv
    Tensor attn_output(x.shape(), attn_output_buf_, false, device_id_);
    if (is_attention_layer_) {
        self_attn_->forward(normed_input, cos, sin, attention_mask, attn_output, stream);
    } else {
        short_conv_->forward(normed_input, attn_output, stream);
    }
    
    // Residual connection
    Tensor hidden_states(x.shape(), hidden_states_buf_, false, device_id_);
    tensor_ops::add(x, attn_output, hidden_states, stream);
    
    // Post attention norm
    Tensor normed_hidden(x.shape(), normed_hidden_buf_, false, device_id_);
    post_attention_layernorm_->forward(hidden_states, normed_hidden, stream);
    
    // MoE block or dense MLP
    Tensor ffn_output(x.shape(), ffn_output_buf_, false, device_id_);
    if (moe_block_) {
        // MoE layer (layers >= 2)
        Tensor router_logits({normed_hidden.size(0) * normed_hidden.size(1), NUM_EXPERTS},
                             router_logits_buf_, false, device_id_);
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
    allocate_persistent_buffers();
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
    free_persistent_buffers();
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

void LFM2Model::allocate_persistent_buffers() {
    size_t cos_bytes = static_cast<size_t>(MAX_SEQ_LEN) * HEAD_DIM * sizeof(float);
    size_t hidden_bytes = static_cast<size_t>(MAX_TOKENS) * HIDDEN_SIZE * sizeof(float);
    size_t mask_bytes = static_cast<size_t>(MAX_BATCH_SIZE) * MAX_SEQ_LEN * sizeof(float);
    size_t logits_bytes = static_cast<size_t>(kMicrobatchSize) * VOCAB_SIZE * sizeof(float);
    size_t ids_bytes = static_cast<size_t>(kMicrobatchSize) * MAX_SEQ_LEN * sizeof(int);

    for (int s = 0; s < kNumStages; ++s) {
        CHECK_CUDA(cudaSetDevice(stage_devices_[s]));
        CHECK_CUDA(cudaMalloc(&cos_buf_[s], cos_bytes));
        CHECK_CUDA(cudaMalloc(&sin_buf_[s], cos_bytes));
    }

    for (int mb = 0; mb < kMaxMicrobatches; ++mb) {
        for (int s = 0; s < kNumStages; ++s) {
            CHECK_CUDA(cudaSetDevice(stage_devices_[s]));
            for (int buf = 0; buf < 2; ++buf) {
                CHECK_CUDA(cudaMalloc(&stage_hidden_bufs_[mb][s][buf], hidden_bytes));
            }
            CHECK_CUDA(cudaMalloc(&stage_mask_bufs_[mb][s], mask_bytes));
        }
        CHECK_CUDA(cudaSetDevice(stage_devices_[kNumStages - 1]));
        CHECK_CUDA(cudaMalloc(&logits_bufs_[mb], logits_bytes));
    }

    CHECK_CUDA(cudaSetDevice(stage_devices_[0]));
    CHECK_CUDA(cudaMalloc(&ids_dev_, ids_bytes));
}

void LFM2Model::free_persistent_buffers() {
    for (int s = 0; s < kNumStages; ++s) {
        CHECK_CUDA(cudaSetDevice(stage_devices_[s]));
        if (cos_buf_[s]) { CHECK_CUDA(cudaFree(cos_buf_[s])); cos_buf_[s] = nullptr; }
        if (sin_buf_[s]) { CHECK_CUDA(cudaFree(sin_buf_[s])); sin_buf_[s] = nullptr; }
    }

    for (int mb = 0; mb < kMaxMicrobatches; ++mb) {
        for (int s = 0; s < kNumStages; ++s) {
            CHECK_CUDA(cudaSetDevice(stage_devices_[s]));
            for (int buf = 0; buf < 2; ++buf) {
                if (stage_hidden_bufs_[mb][s][buf]) {
                    CHECK_CUDA(cudaFree(stage_hidden_bufs_[mb][s][buf]));
                    stage_hidden_bufs_[mb][s][buf] = nullptr;
                }
            }
            if (stage_mask_bufs_[mb][s]) {
                CHECK_CUDA(cudaFree(stage_mask_bufs_[mb][s]));
                stage_mask_bufs_[mb][s] = nullptr;
            }
        }
        CHECK_CUDA(cudaSetDevice(stage_devices_[kNumStages - 1]));
        if (logits_bufs_[mb]) {
            CHECK_CUDA(cudaFree(logits_bufs_[mb]));
            logits_bufs_[mb] = nullptr;
        }
    }

    if (ids_dev_) {
        CHECK_CUDA(cudaSetDevice(stage_devices_[0]));
        CHECK_CUDA(cudaFree(ids_dev_));
        ids_dev_ = nullptr;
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
    if (num_samples <= 0) return;

    CHECK_CUDA(cudaSetDevice(stage_devices_[0]));
    size_t free_before = 0, total_before = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_before, &total_before));

    const int microbatch_size = kMicrobatchSize;
    const int num_microbatches = num_samples / microbatch_size;
    if (num_microbatches > kMaxMicrobatches) {
        fprintf(stderr, "Error: num_microbatches (%d) exceeds kMaxMicrobatches (%d)\n",
                num_microbatches, kMaxMicrobatches);
        fprintf(stderr, "  num_samples: %d, microbatch_size: %d\n", num_samples, microbatch_size);
        exit(EXIT_FAILURE);
    }

    std::array<size_t, kNumStages> stage_start{};
    std::array<size_t, kNumStages> stage_end{};
    for (int s = 0; s < kNumStages; ++s) {
        stage_start[s] = static_cast<size_t>(s) * kLayersPerStage;
        stage_end[s] = (s == kNumStages - 1) ? NUM_HIDDEN_LAYERS : stage_start[s] + kLayersPerStage;
    }

    for (int s = 0; s < kNumStages; ++s) {
        CHECK_CUDA(cudaSetDevice(stage_devices_[s]));
        Tensor cos_view({seq_len, HEAD_DIM}, cos_buf_[s], false, stage_devices_[s]);
        Tensor sin_view({seq_len, HEAD_DIM}, sin_buf_[s], false, stage_devices_[s]);
        rotary_embeds_[s]->forward(seq_len, cos_view, sin_view, stage_streams_[s]);
    }

    std::vector<int> microbatch_actual(num_microbatches);
    for (int mb = 0; mb < num_microbatches; ++mb) {
        int remaining = num_samples - mb * microbatch_size;
        microbatch_actual[mb] = remaining > microbatch_size ? microbatch_size : remaining;
    }

    std::vector<std::array<cudaEvent_t, kNumStages>> mb_events(num_microbatches);
    for (int mb = 0; mb < num_microbatches; ++mb) {
        for (int s = 0; s < kNumStages; ++s) {
            CHECK_CUDA(cudaSetDevice(stage_devices_[s]));
            CHECK_CUDA(cudaEventCreateWithFlags(&mb_events[mb][s], cudaEventDisableTiming));
        }
    }

    std::array<std::array<int, kNumStages>, kMaxMicrobatches> active_idx{};
    for (int t = 0; t < num_microbatches + kNumStages - 1; ++t) {
        for (int stage = 0; stage < kNumStages; ++stage) {
            int mb = t - stage;
            if (mb < 0 || mb >= num_microbatches) continue;

            const int batch = microbatch_actual[mb];
            cudaStream_t stream = stage_streams_[stage];
            int device_id = stage_devices_[stage];
            CHECK_CUDA(cudaSetDevice(device_id));

            Tensor cos_view({seq_len, HEAD_DIM}, cos_buf_[stage], false, device_id);
            Tensor sin_view({seq_len, HEAD_DIM}, sin_buf_[stage], false, device_id);
            Tensor mask_view({static_cast<size_t>(batch), seq_len}, stage_mask_bufs_[mb][stage], false, device_id);

            if (stage == 0) {
                const int* host_ptr = input_ids_host + static_cast<size_t>(mb) * microbatch_size * seq_len;
                size_t copy_elems = static_cast<size_t>(batch) * seq_len;
                CHECK_CUDA(cudaMemcpyAsync(ids_dev_, host_ptr,
                                           copy_elems * sizeof(int),
                                           cudaMemcpyHostToDevice, stream));

                int mask_blocks = (batch * static_cast<int>(seq_len) + BLOCK - 1) / BLOCK;
                build_attention_mask_kernel<<<mask_blocks, BLOCK, 0, stream>>>(
                    ids_dev_, mask_view.data(), batch, static_cast<int>(seq_len));
                CHECK_CUDA(cudaGetLastError());

                Tensor stage_input({static_cast<size_t>(batch), seq_len, HIDDEN_SIZE},
                                   stage_hidden_bufs_[mb][stage][0], false, device_id);
                int tokens_per_sample = static_cast<int>(seq_len);
                int hidden_per_token = static_cast<int>(HIDDEN_SIZE);
                int blocks = static_cast<int>(((size_t)tokens_per_sample * hidden_per_token + BLOCK - 1) / BLOCK);
                for (int b = 0; b < batch; ++b) {
                    const int* ids_ptr = ids_dev_ + static_cast<size_t>(b) * seq_len;
                    float* out_ptr = stage_input.data() + static_cast<size_t>(b) * seq_len * HIDDEN_SIZE;
                    embedding_lookup_kernel<<<blocks, BLOCK, 0, stream>>>(
                        ids_ptr, embed_tokens_.data(), out_ptr,
                        tokens_per_sample, hidden_per_token);
                    CHECK_CUDA(cudaGetLastError());
                }

                int work_idx = 0;
                const Tensor* mask_ptr = &mask_view;
                for (size_t i = stage_start[stage]; i < stage_end[stage]; ++i) {
                    Tensor in_view({static_cast<size_t>(batch), seq_len, HIDDEN_SIZE},
                                   stage_hidden_bufs_[mb][stage][work_idx], false, device_id);
                    int out_idx = work_idx ^ 1;
                    Tensor out_view({static_cast<size_t>(batch), seq_len, HIDDEN_SIZE},
                                    stage_hidden_bufs_[mb][stage][out_idx], false, device_id);
                    layers_[i]->forward(in_view, cos_view, sin_view, mask_ptr, out_view, stream);
                    work_idx = out_idx;
                }

                active_idx[mb][stage] = work_idx;
                CHECK_CUDA(cudaEventRecord(mb_events[mb][stage], stream));
            } else {
                CHECK_CUDA(cudaStreamWaitEvent(stream, mb_events[mb][stage - 1], 0));

                int prev_idx = active_idx[mb][stage - 1];
                Tensor prev_view({static_cast<size_t>(batch), seq_len, HIDDEN_SIZE},
                                 stage_hidden_bufs_[mb][stage - 1][prev_idx], false,
                                 stage_devices_[stage - 1]);
                Tensor stage_input({static_cast<size_t>(batch), seq_len, HIDDEN_SIZE},
                                   stage_hidden_bufs_[mb][stage][0], false, device_id);
                tensor_copy_peer(stage_input, prev_view, stream);

                Tensor prev_mask({static_cast<size_t>(batch), seq_len}, stage_mask_bufs_[mb][stage - 1],
                                 false, stage_devices_[stage - 1]);
                tensor_copy_peer(mask_view, prev_mask, stream);
                const Tensor* mask_ptr = &mask_view;

                int work_idx = 0;
                for (size_t i = stage_start[stage]; i < stage_end[stage]; ++i) {
                    Tensor in_view({static_cast<size_t>(batch), seq_len, HIDDEN_SIZE},
                                   stage_hidden_bufs_[mb][stage][work_idx], false, device_id);
                    int out_idx = work_idx ^ 1;
                    Tensor out_view({static_cast<size_t>(batch), seq_len, HIDDEN_SIZE},
                                    stage_hidden_bufs_[mb][stage][out_idx], false, device_id);
                    layers_[i]->forward(in_view, cos_view, sin_view, mask_ptr, out_view, stream);
                    work_idx = out_idx;
                }

                active_idx[mb][stage] = work_idx;

                if (stage == kNumStages - 1) {
                    Tensor stage_out({static_cast<size_t>(batch), seq_len, HIDDEN_SIZE},
                                     stage_hidden_bufs_[mb][stage][work_idx], false, device_id);
                    int norm_idx = work_idx ^ 1;
                    Tensor normed_output({static_cast<size_t>(batch), seq_len, HIDDEN_SIZE},
                                         stage_hidden_bufs_[mb][stage][norm_idx], false, device_id);
                    norm_->forward(stage_out, normed_output, stream);

                    Tensor last_hidden({static_cast<size_t>(batch), HIDDEN_SIZE},
                                       stage_hidden_bufs_[mb][stage][work_idx], false, device_id);
                    for (int b = 0; b < batch; ++b) {
                        const float* src = normed_output.data() +
                                           ((static_cast<size_t>(b) * seq_len + (seq_len - 1)) * HIDDEN_SIZE);
                        float* dst = last_hidden.data() + static_cast<size_t>(b) * HIDDEN_SIZE;
                        CHECK_CUDA(cudaMemcpyAsync(dst, src, HIDDEN_SIZE * sizeof(float),
                                                   cudaMemcpyDeviceToDevice, stream));
                    }

                    Tensor logits_dev({static_cast<size_t>(batch), VOCAB_SIZE},
                                      logits_bufs_[mb], false, device_id);
                    tensor_ops::matmul_transposed(last_hidden, lm_head_, logits_dev, stream);

                    size_t host_offset = static_cast<size_t>(mb * microbatch_size) * VOCAB_SIZE;
                    CHECK_CUDA(cudaMemcpyAsync(output_host + host_offset, logits_dev.data(),
                                               static_cast<size_t>(batch) * VOCAB_SIZE * sizeof(float),
                                               cudaMemcpyDeviceToHost, stream));
                }

                CHECK_CUDA(cudaEventRecord(mb_events[mb][stage], stream));
            }
        }
    }

    CHECK_CUDA(cudaSetDevice(stage_devices_[kNumStages - 1]));
    CHECK_CUDA(cudaStreamSynchronize(stage_streams_[kNumStages - 1]));

    for (int mb = 0; mb < num_microbatches; ++mb) {
        for (int s = 0; s < kNumStages; ++s) {
            CHECK_CUDA(cudaSetDevice(stage_devices_[s]));
            CHECK_CUDA(cudaEventDestroy(mb_events[mb][s]));
        }
    }

    size_t free_after = 0, total_after = 0;
    CHECK_CUDA(cudaSetDevice(stage_devices_[0]));
    CHECK_CUDA(cudaMemGetInfo(&free_after, &total_after));
    if (free_before != free_after) {
        fprintf(stderr, "Forward allocation check failed: free memory changed from %zu to %zu\n",
                free_before, free_after);
        exit(EXIT_FAILURE);
    }
}
