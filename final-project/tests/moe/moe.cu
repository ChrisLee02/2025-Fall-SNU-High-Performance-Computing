#include "moe.h"
#include "util.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <vector>
#include <cmath>

#define CHECK_CUDA(call)                                              \
  do {                                                                \
    cudaError_t status_ = call;                                       \
    if (status_ != cudaSuccess) {                                     \
      fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__, \
              cudaGetErrorString(status_));                           \
      exit(EXIT_FAILURE);                                             \
    }                                                                 \
  } while (0)

static float *x_gpu, *gate_gpu, *expert_bias_gpu, *output_gpu;
static float **expert_w1_gpu, **expert_w2_gpu, **expert_w3_gpu;
static float **expert_w1_gpu_ptrs, **expert_w2_gpu_ptrs, **expert_w3_gpu_ptrs;
static int g_num_experts = 0;

// MoE configuration flags (match src/model.cu behavior)
static const float ROUTED_SCALING_FACTOR = 1.0f;
static const bool NORM_TOPK_PROB = true;
static const bool USE_EXPERT_BIAS = true;

__device__ inline float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

#define TILE_SIZE 32
__global__ void matmul_BT_kernel(const float* A,
                                 const float* B,
                                 float* C,
                                 int M, int N, int K)
{
    __shared__ float A_Tile[TILE_SIZE][TILE_SIZE];
    __shared__ float B_Tile[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float sum = 0.0f;

    for (int t = 0; t < (K + TILE_SIZE - 1) / TILE_SIZE; t++) {
        int A_col = t * TILE_SIZE + threadIdx.x;
        int B_col = t * TILE_SIZE + threadIdx.y;

        if (row < M && A_col < K)
            A_Tile[threadIdx.y][threadIdx.x] = A[row * K + A_col];
        else
            A_Tile[threadIdx.y][threadIdx.x] = 0.0f;

        if (col < N && B_col < K)
            B_Tile[threadIdx.y][threadIdx.x] = B[col * K + B_col];
        else
            B_Tile[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        for (int k = 0; k < TILE_SIZE; k++)
            sum += A_Tile[threadIdx.y][k] * B_Tile[k][threadIdx.x];

        __syncthreads();
    }

    if (row < M && col < N)
        C[row * N + col] = sum;
}

__global__ void route_topk_kernel(const float* __restrict__ router_logits,
                                  const float* __restrict__ expert_bias,
                                  int* __restrict__ topk_idx,
                                  float* __restrict__ topk_weight,
                                  int num_experts,
                                  int num_experts_per_tok) {
    int t = blockIdx.x;
    if (threadIdx.x > 0) return;

    // local buffers on stack (num_experts is small)
    float weights[64];
    float scores[64];

    for (int e = 0; e < num_experts; ++e) {
        float logit = router_logits[t * num_experts + e];
        float w = sigmoidf(logit);
        weights[e] = w;
        float score = USE_EXPERT_BIAS ? (w + expert_bias[e]) : w;
        scores[e] = score;
    }

    // select top-k
    float selected_w[8];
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
        selected_w[k] = weights[best];
        scores[best] = -1e20f; // mark used
    }

    if (NORM_TOPK_PROB) {
        float sum = 0.0f;
        for (int k = 0; k < num_experts_per_tok; ++k) sum += selected_w[k];
        if (sum > 1e-6f) {
            for (int k = 0; k < num_experts_per_tok; ++k) selected_w[k] /= sum;
        }
    }

    for (int k = 0; k < num_experts_per_tok; ++k) {
        topk_weight[t * num_experts_per_tok + k] = selected_w[k] * ROUTED_SCALING_FACTOR;
    }
}

__global__ void compute_w1_w3_kernel(const float* __restrict__ x,
                                     float** __restrict__ w1_ptrs,
                                     float** __restrict__ w3_ptrs,
                                     const int* __restrict__ topk_idx,
                                     float* __restrict__ w1_out,
                                     float* __restrict__ w3_out,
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

        float s1 = 0.0f;
        float s3 = 0.0f;
        for (int h = 0; h < hidden_size; ++h) {
            float xv = x_ptr[h];
            s1 += w1[h] * xv;
            s3 += w3[h] * xv;
        }

        int base = tok_k * expert_hidden_size + d;
        w1_out[base] = s1;
        w3_out[base] = s3;
    }
}

__global__ void gate_kernel(const float* __restrict__ w1_out,
                            const float* __restrict__ w3_out,
                            float* __restrict__ gate_out,
                            int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float v1 = w1_out[idx];
    float v3 = w3_out[idx];
    gate_out[idx] = (v1 / (1.0f + expf(-v1))) * v3; // silu(v1) * v3
}

__global__ void finalize_output_kernel(const float* __restrict__ x,
                                       float** __restrict__ w2_ptrs,
                                       const int* __restrict__ topk_idx,
                                       const float* __restrict__ topk_weight,
                                       const float* __restrict__ gate_out,
                                       float* __restrict__ output,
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

void moe_initialize(int batch, int seq_len, int hidden_size, int num_experts, 
                   int num_experts_per_tok, int expert_hidden_size,
                   float *gate, float **expert_w1, float **expert_w2, float **expert_w3, float *expert_bias) {
    g_num_experts = num_experts;
    
    CHECK_CUDA(cudaMalloc(&x_gpu, batch * seq_len * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&gate_gpu, num_experts * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&expert_bias_gpu, num_experts * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&output_gpu, batch * seq_len * hidden_size * sizeof(float)));
    
    // Allocate expert weights
    expert_w1_gpu = (float**)malloc(num_experts * sizeof(float*));
    expert_w2_gpu = (float**)malloc(num_experts * sizeof(float*));
    expert_w3_gpu = (float**)malloc(num_experts * sizeof(float*));
    
    for (int i = 0; i < num_experts; i++) {
        CHECK_CUDA(cudaMalloc(&expert_w1_gpu[i], expert_hidden_size * hidden_size * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&expert_w2_gpu[i], hidden_size * expert_hidden_size * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&expert_w3_gpu[i], expert_hidden_size * hidden_size * sizeof(float)));
    }
    
    // Allocate device array of pointers
    CHECK_CUDA(cudaMalloc(&expert_w1_gpu_ptrs, num_experts * sizeof(float*)));
    CHECK_CUDA(cudaMalloc(&expert_w2_gpu_ptrs, num_experts * sizeof(float*)));
    CHECK_CUDA(cudaMalloc(&expert_w3_gpu_ptrs, num_experts * sizeof(float*)));
    
    CHECK_CUDA(cudaMemcpy(expert_w1_gpu_ptrs, expert_w1_gpu, num_experts * sizeof(float*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(expert_w2_gpu_ptrs, expert_w2_gpu, num_experts * sizeof(float*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(expert_w3_gpu_ptrs, expert_w3_gpu, num_experts * sizeof(float*), cudaMemcpyHostToDevice));
    
    // Copy static weights to GPU
    CHECK_CUDA(cudaMemcpy(gate_gpu, gate, num_experts * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(expert_bias_gpu, expert_bias, num_experts * sizeof(float), cudaMemcpyHostToDevice));
    
    for (int i = 0; i < num_experts; i++) {
        CHECK_CUDA(cudaMemcpy(expert_w1_gpu[i], expert_w1[i], expert_hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(expert_w2_gpu[i], expert_w2[i], hidden_size * expert_hidden_size * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(expert_w3_gpu[i], expert_w3[i], expert_hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    }
}

void moe(float *x, float *gate, float **expert_w1, float **expert_w2, float **expert_w3,
         float *expert_bias, float *output, int batch, int seq_len, int hidden_size, 
         int num_experts, int num_experts_per_tok, int expert_hidden_size) {
    
    int num_tokens = batch * seq_len;
    
    // Initialize output to zero
    memset(output, 0, num_tokens * hidden_size * sizeof(float));
    
    // Copy input data to GPU
    CHECK_CUDA(cudaMemcpy(x_gpu, x, num_tokens * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(output_gpu, 0, num_tokens * hidden_size * sizeof(float)));
    
    // Temporary buffers
    float *router_logits_gpu;
    int *topk_idx_gpu;
    float *topk_weight_gpu;
    float *w1_out_gpu, *w3_out_gpu, *gate_out_gpu;

    CHECK_CUDA(cudaMalloc(&router_logits_gpu, num_tokens * num_experts * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&topk_idx_gpu, num_tokens * num_experts_per_tok * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&topk_weight_gpu, num_tokens * num_experts_per_tok * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&w1_out_gpu, num_tokens * num_experts_per_tok * expert_hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&w3_out_gpu, num_tokens * num_experts_per_tok * expert_hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&gate_out_gpu, num_tokens * num_experts_per_tok * expert_hidden_size * sizeof(float)));

    // router logits = x @ gate^T
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((num_experts + TILE_SIZE - 1) / TILE_SIZE,
              (num_tokens + TILE_SIZE - 1) / TILE_SIZE);
    matmul_BT_kernel<<<grid, block>>>(x_gpu, gate_gpu, router_logits_gpu,
                                   num_tokens, num_experts, hidden_size);

    // route + topk
    route_topk_kernel<<<num_tokens, 1>>>(router_logits_gpu, expert_bias_gpu,
                                         topk_idx_gpu, topk_weight_gpu,
                                         num_experts, num_experts_per_tok);

    // w1, w3 projections for selected experts
    int tokk = num_tokens * num_experts_per_tok;
    int threads_eh = expert_hidden_size;
    if (threads_eh > 256) threads_eh = 256;
    compute_w1_w3_kernel<<<tokk, threads_eh>>>(x_gpu, expert_w1_gpu_ptrs, expert_w3_gpu_ptrs,
                                               topk_idx_gpu, w1_out_gpu, w3_out_gpu,
                                               hidden_size, expert_hidden_size, num_experts_per_tok);

    // gate_out = silu(w1_out) * w3_out
    int total_gate = tokk * expert_hidden_size;
    gate_kernel<<<(total_gate + 255) / 256, 256>>>(w1_out_gpu, w3_out_gpu, gate_out_gpu, total_gate);

    // final output accumulation
    finalize_output_kernel<<<num_tokens, 256>>>(x_gpu, expert_w2_gpu_ptrs, topk_idx_gpu,
                                                topk_weight_gpu, gate_out_gpu, output_gpu,
                                                hidden_size, expert_hidden_size, num_experts_per_tok);

    CHECK_CUDA(cudaFree(router_logits_gpu));
    CHECK_CUDA(cudaFree(topk_idx_gpu));
    CHECK_CUDA(cudaFree(topk_weight_gpu));
    CHECK_CUDA(cudaFree(w1_out_gpu));
    CHECK_CUDA(cudaFree(w3_out_gpu));
    CHECK_CUDA(cudaFree(gate_out_gpu));
    
    // Copy output back to host
    CHECK_CUDA(cudaMemcpy(output, output_gpu, num_tokens * hidden_size * sizeof(float), cudaMemcpyDeviceToHost));
}

void moe_finalize() {
    CHECK_CUDA(cudaFree(x_gpu));
    CHECK_CUDA(cudaFree(gate_gpu));
    CHECK_CUDA(cudaFree(expert_bias_gpu));
    CHECK_CUDA(cudaFree(output_gpu));
    
    for (int i = 0; i < g_num_experts; i++) {
        CHECK_CUDA(cudaFree(expert_w1_gpu[i]));
        CHECK_CUDA(cudaFree(expert_w2_gpu[i]));
        CHECK_CUDA(cudaFree(expert_w3_gpu[i]));
    }
    
    CHECK_CUDA(cudaFree(expert_w1_gpu_ptrs));
    CHECK_CUDA(cudaFree(expert_w2_gpu_ptrs));
    CHECK_CUDA(cudaFree(expert_w3_gpu_ptrs));
    
    free(expert_w1_gpu);
    free(expert_w2_gpu);
    free(expert_w3_gpu);
}
