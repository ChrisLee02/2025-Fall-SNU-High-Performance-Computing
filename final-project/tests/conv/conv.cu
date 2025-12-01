#include "conv.h"
#include "util.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BLOCK_SIZE 16

#define CHECK_CUDA(call)                                              \
  do {                                                                \
    cudaError_t status_ = call;                                       \
    if (status_ != cudaSuccess) {                                     \
      fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__, \
              cudaGetErrorString(status_));                           \
      exit(EXIT_FAILURE);                                             \
    }                                                                 \
  } while (0)

static float *x_gpu, *conv_weight_gpu, *in_proj_weight_gpu, *out_proj_weight_gpu, *output_gpu;

__global__ void matmul_kernel(const float* A, const float* B, float* C,
                              int M, int N, int K) {
    __shared__ float As[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float Bs[BLOCK_SIZE][BLOCK_SIZE];

    int row = blockIdx.y * BLOCK_SIZE + threadIdx.y;
    int col = blockIdx.x * BLOCK_SIZE + threadIdx.x;

    float val = 0.0f;
    for (int t = 0; t < (K + BLOCK_SIZE - 1) / BLOCK_SIZE; ++t) {
        int k = t * BLOCK_SIZE + threadIdx.x;
        int i = t * BLOCK_SIZE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < M && k < K) ? A[row * K + k] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (col < N && i < K) ? B[col * K + i] : 0.0f;
        __syncthreads();
        for (int kk = 0; kk < BLOCK_SIZE; ++kk) {
            val += As[threadIdx.y][kk] * Bs[kk][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = val;
}

__global__ void transpose_bsh_to_bchs(const float* __restrict__ in,
                                      float* __restrict__ out,
                                      int batch, int seq_len, int hidden3) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * seq_len * hidden3;
    if (idx >= total) return;
    int b = idx / (seq_len * hidden3);
    int rem = idx % (seq_len * hidden3);
    int s = rem / hidden3;
    int c = rem % hidden3;
    out[b * hidden3 * seq_len + c * seq_len + s] = in[idx];
}

__global__ void split_gate_kernel(const float* __restrict__ BCx,
                                  float* __restrict__ C_out,
                                  float* __restrict__ Bx_out,
                                  int hidden_size, int seq_len) {
}

__global__ void split_gate_kernel_flat(const float* __restrict__ BCx,
                                       float* __restrict__ C_out,
                                       float* __restrict__ Bx_out,
                                       int hidden_size, int seq_len, int batch) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * hidden_size * seq_len;
    if (idx >= total) return;
    int b = idx / (hidden_size * seq_len);
    int rem = idx % (hidden_size * seq_len);
    int h = rem / seq_len;
    int s = rem % seq_len;

    int base = b * 3 * hidden_size * seq_len + h * seq_len + s;
    float B = BCx[base];
    float C = BCx[base + hidden_size * seq_len];
    float x_gate = BCx[base + 2 * hidden_size * seq_len];
    C_out[idx] = C;
    Bx_out[idx] = B * x_gate;
}

__global__ void causal_conv_kernel(const float* __restrict__ Bx,
                                   const float* __restrict__ conv_weight,
                                   float* __restrict__ conv_out,
                                   int seq_len, int kernel_size, int hidden_size) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int base = b * hidden_size * seq_len + h * seq_len;
    for (int s = threadIdx.x; s < seq_len; s += blockDim.x) {
        float sum = 0.0f;
        for (int k = 0; k < kernel_size; ++k) {
            int pos = s - (kernel_size - 1) + k;
            if (pos >= 0) {
                sum += Bx[base + pos] * conv_weight[h * kernel_size + k];
            }
        }
        conv_out[base + s] = sum;
    }
}

__global__ void elemwise_mul(const float* __restrict__ a,
                             const float* __restrict__ b,
                             float* __restrict__ out,
                             int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = a[idx] * b[idx];
}

__global__ void transpose_bchs_to_bsh(const float* __restrict__ in,
                                      float* __restrict__ out,
                                      int batch, int seq_len, int hidden_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * hidden_size * seq_len;
    if (idx >= total) return;
    int b = idx / (hidden_size * seq_len);
    int rem = idx % (hidden_size * seq_len);
    int h = rem / seq_len;
    int s = rem % seq_len;
    out[b * seq_len * hidden_size + s * hidden_size + h] =
        in[b * hidden_size * seq_len + h * seq_len + s];
}

void conv_initialize(int batch, int seq_len, int hidden_size, int kernel_size,
                     float *conv_weight, float *in_proj_weight, float *out_proj_weight) {
    CHECK_CUDA(cudaMalloc(&x_gpu, batch * seq_len * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&conv_weight_gpu, hidden_size * kernel_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&in_proj_weight_gpu, 3 * hidden_size * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&out_proj_weight_gpu, hidden_size * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&output_gpu, batch * seq_len * hidden_size * sizeof(float)));
    
    // Copy static weights to GPU
    CHECK_CUDA(cudaMemcpy(conv_weight_gpu, conv_weight, hidden_size * kernel_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(in_proj_weight_gpu, in_proj_weight, 3 * hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(out_proj_weight_gpu, out_proj_weight, hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
}

void conv(float *x, float *conv_weight, float *in_proj_weight, float *out_proj_weight,
          float *output, int batch, int seq_len, int hidden_size, int kernel_size) {
    
    // Copy input data to GPU
    CHECK_CUDA(cudaMemcpy(x_gpu, x, batch * seq_len * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    
    // Allocate temporaries
    float *in_proj_out_gpu, *BCx_gpu, *C_gpu, *Bx_gpu, *conv_out_gpu, *y_pre_gpu, *y_pre_transposed_gpu;
    CHECK_CUDA(cudaMalloc(&in_proj_out_gpu, batch * seq_len * 3 * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&BCx_gpu, batch * 3 * hidden_size * seq_len * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&C_gpu, batch * hidden_size * seq_len * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&Bx_gpu, batch * hidden_size * seq_len * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&conv_out_gpu, batch * hidden_size * seq_len * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&y_pre_gpu, batch * hidden_size * seq_len * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&y_pre_transposed_gpu, batch * seq_len * hidden_size * sizeof(float)));

    // in_proj: (B*S, H) x (H, 3H) -> (B*S, 3H)
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((3 * hidden_size + BLOCK_SIZE - 1) / BLOCK_SIZE,
              (batch * seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE);
    matmul_kernel<<<grid, block>>>(
        x_gpu,
        in_proj_weight_gpu,
        in_proj_out_gpu,
        batch * seq_len,
        3 * hidden_size,
        hidden_size);

    // transpose to (B, 3H, S)
    int total_bsh = batch * seq_len * 3 * hidden_size;
    transpose_bsh_to_bchs<<<(total_bsh + 255) / 256, 256>>>(
        in_proj_out_gpu, BCx_gpu, batch, seq_len, 3 * hidden_size);

    // split/gate
    int total_split = batch * hidden_size * seq_len;
    split_gate_kernel_flat<<<(total_split + 255) / 256, 256>>>(
        BCx_gpu, C_gpu, Bx_gpu, hidden_size, seq_len, batch);

    // causal conv
    dim3 grid_conv(batch, hidden_size);
    int threads_seq = seq_len < 256 ? seq_len : 256;
    causal_conv_kernel<<<grid_conv, threads_seq>>>(
        Bx_gpu, conv_weight_gpu, conv_out_gpu, seq_len, kernel_size, hidden_size);

    // y_pre = C * conv_out
    elemwise_mul<<<(total_split + 255) / 256, 256>>>(C_gpu, conv_out_gpu, y_pre_gpu, total_split);

    // transpose back to (B, S, H)
    transpose_bchs_to_bsh<<<(total_split + 255) / 256, 256>>>(
        y_pre_gpu, y_pre_transposed_gpu, batch, seq_len, hidden_size);

    // out_proj: (B*S, H) x (H, H) -> (B*S, H)
    dim3 grid_out((hidden_size + BLOCK_SIZE - 1) / BLOCK_SIZE,
                  (batch * seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE);
    matmul_kernel<<<grid_out, block>>>(
        y_pre_transposed_gpu,
        out_proj_weight_gpu,
        output_gpu,
        batch * seq_len,
        hidden_size,
        hidden_size);

    CHECK_CUDA(cudaFree(in_proj_out_gpu));
    CHECK_CUDA(cudaFree(BCx_gpu));
    CHECK_CUDA(cudaFree(C_gpu));
    CHECK_CUDA(cudaFree(Bx_gpu));
    CHECK_CUDA(cudaFree(conv_out_gpu));
    CHECK_CUDA(cudaFree(y_pre_gpu));
    CHECK_CUDA(cudaFree(y_pre_transposed_gpu));

    // Copy result back to host
    CHECK_CUDA(cudaMemcpy(output, output_gpu, batch * seq_len * hidden_size * sizeof(float), cudaMemcpyDeviceToHost));
}

void conv_finalize() {
    CHECK_CUDA(cudaFree(x_gpu));
    CHECK_CUDA(cudaFree(conv_weight_gpu));
    CHECK_CUDA(cudaFree(in_proj_weight_gpu));
    CHECK_CUDA(cudaFree(out_proj_weight_gpu));
    CHECK_CUDA(cudaFree(output_gpu));
}
