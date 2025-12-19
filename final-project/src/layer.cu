#include "layer.h"
#include <iostream>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cfloat>
#include <vector>
#include <cuda_runtime.h>

namespace {
constexpr int BLOCK = 1024;

__global__ void add_kernel(const float* a, const float* b, float* c, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) c[idx] = a[idx] + b[idx];
}

__global__ void add_scalar_kernel(const float* a, float b, float* c, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) c[idx] = a[idx] + b;
}

__global__ void mul_kernel(const float* a, const float* b, float* c, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) c[idx] = a[idx] * b[idx];
}

__global__ void mul_scalar_kernel(const float* a, float b, float* c, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) c[idx] = a[idx] * b;
}

__global__ void sigmoid_kernel(const float* x, float* y, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n){
        y[idx] = 1.0f / (1.0f + expf(-x[idx]));
    }
}

__global__ void silu_kernel(const float* x, float* y, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = x[idx];
        float inv = 1.0f / (1.0f + expf(-v));
        y[idx] = v * inv;
    }
}

__global__ void softmax_kernel(const float* x, float* y, int inner_size) {
    extern __shared__ float sh[];
    float* maxbuf = sh;
    float* sumbuf = sh + blockDim.x;

    int row = blockIdx.x;
    const float* row_ptr = x + row * inner_size;
    float local_max = -FLT_MAX;
    for (int j = threadIdx.x; j < inner_size; j += blockDim.x) {
        local_max = fmaxf(local_max, row_ptr[j]);
    }
    maxbuf[threadIdx.x] = local_max;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            maxbuf[threadIdx.x] = fmaxf(maxbuf[threadIdx.x], maxbuf[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    float row_max = maxbuf[0];

    float local_sum = 0.0f;
    for (int j = threadIdx.x; j < inner_size; j += blockDim.x) {
        local_sum += expf(row_ptr[j] - row_max);
    }
    sumbuf[threadIdx.x] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sumbuf[threadIdx.x] += sumbuf[threadIdx.x + stride];
        }
        __syncthreads();
    }
    float row_sum_inv = 1.0f / (sumbuf[0] + 1e-9f);

    for (int j = threadIdx.x; j < inner_size; j += blockDim.x) {
        y[row * inner_size + j] = expf(row_ptr[j] - row_max) * row_sum_inv;
    }
}

__global__ void rms_norm_kernel(const float* x, const float* weight, float* y,
                                size_t hidden_size, float eps, size_t outer) {
    extern __shared__ float sh[];
    (void)outer;
    size_t row = blockIdx.x;
    const float* row_ptr = x + row * hidden_size;
    float* reduce = sh;

    float sum = 0.0f;
    for (size_t i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float v = row_ptr[i];
        sum += v * v;
    }
    reduce[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < (size_t)stride) {
            reduce[threadIdx.x] += reduce[threadIdx.x + stride];
        }
        __syncthreads();
    }
    float inv_hidden = 1.0f / hidden_size;
    float mean_sq = reduce[0] * inv_hidden;
    float rms_inv = 1.0f / sqrtf(mean_sq + eps);
    for (size_t i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        y[row * hidden_size + i] = (row_ptr[i] * rms_inv) * weight[i];
    }
}

__global__ void rope_kernel(float* q, const float* cos, const float* sin,
                            size_t batch, size_t heads, size_t seq, size_t head_dim) {
    size_t half_dim = head_dim >> 1;
    size_t s = blockIdx.x;      // sequence dimension
    size_t h = blockIdx.y;      // head dimension
    size_t b = blockIdx.z;      // batch dimension

    for (size_t d = threadIdx.x; d < half_dim; d += blockDim.x) {
        size_t base = ((b * heads + h) * seq + s) * head_dim;
        float q1 = q[base + d];
        float q2 = q[base + d + half_dim];
        q[base + d] = q1 * cos[s * head_dim + d] - q2 * sin[s * head_dim + d];
        q[base + d + half_dim] =
            q2 * cos[s * head_dim + d + half_dim] + q1 * sin[s * head_dim + d + half_dim];
    }
}

__global__ void rope_table_kernel(size_t head_dim, size_t max_seq_len, float theta,
                                  float* cos, float* sin, const float* inv_freq) {
    size_t half_dim = head_dim >> 1;
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t pos = idx / half_dim;
    size_t d = idx - pos * half_dim;
    if (pos >= max_seq_len || d >= half_dim) return;

    float angle = static_cast<float>(pos) * inv_freq[d];
    float c = cosf(angle);
    float s = sinf(angle);
    size_t base = pos * head_dim;
    cos[base + d] = c;
    cos[base + d + half_dim] = c;
    sin[base + d] = s;
    sin[base + d + half_dim] = s;
}

__global__ void repeat_kv_kernel(const float* x, float* y, size_t batch, size_t heads,
                                 size_t n_rep, size_t seq, size_t head_dim) {
    size_t b = blockIdx.z;
    size_t h = blockIdx.y;
    size_t s = blockIdx.x;
    size_t rep = threadIdx.y;
    if (rep >= n_rep) return;

    size_t out_h = h * n_rep + rep;
    size_t base_in = ((b * heads + h) * seq + s) * head_dim;
    size_t base_out = ((b * heads * n_rep + out_h) * seq + s) * head_dim;

    for (size_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        y[base_out + d] = x[base_in + d];
    }
}

__global__ void conv1d_kernel(const float* x, const float* weight, const float* bias,
                              float* y, size_t batch, size_t channels,
                              size_t seq_len, size_t kernel_size) {
    size_t s = blockIdx.x * blockDim.x + threadIdx.x;
    size_t c = blockIdx.y;
    size_t b = blockIdx.z;
    if (s >= seq_len || c >= channels || b >= batch) return;

    size_t idx = (b * channels + c) * seq_len + s;
    float sum = 0.0f;
    for (size_t k = 0; k < kernel_size; ++k) {
        int input_pos = static_cast<int>(s) - (static_cast<int>(kernel_size) - 1) + static_cast<int>(k);
        if (input_pos >= 0) {
            size_t in_idx = (b * channels + c) * seq_len + input_pos;
            sum += x[in_idx] * weight[c * kernel_size + k];
        }
    }
    if (bias) sum += bias[c];
    y[idx] = sum;
}

__global__ void transpose3d_kernel(const float* src, float* dst,
                                   size_t dim0, size_t dim1, size_t dim2) {
    size_t k = blockIdx.x * blockDim.x + threadIdx.x;
    size_t j = blockIdx.y;
    size_t i = blockIdx.z;
    if (k >= dim2 || j >= dim1 || i >= dim0) return;

    size_t src_idx = (i * dim1 + j) * dim2 + k;
    size_t dst_idx = (i * dim2 + k) * dim1 + j;
    dst[dst_idx] = src[src_idx];
}

__global__ void transpose4d_12_kernel(const float* src, float* dst,
                                      size_t b, size_t s, size_t h, size_t d) {
    size_t s_idx = blockIdx.x;
    size_t h_idx = blockIdx.y;
    size_t b_idx = blockIdx.z;

    for (size_t d_idx = threadIdx.x; d_idx < d; d_idx += blockDim.x) {
        size_t src_idx = ((b_idx * s + s_idx) * h + h_idx) * d + d_idx;
        size_t dst_idx = ((b_idx * h + h_idx) * s + s_idx) * d + d_idx;
        dst[dst_idx] = src[src_idx];
    }
}



#define SMEM_PAD_M 4
#define SMEM_PAD_N 4

template<int TILE_M, int TILE_N, int TILE_K, int THREAD_M, int THREAD_N, bool IS_B_TRANSPOSED=false>
__global__ void __launch_bounds__((TILE_M/THREAD_M) * (TILE_N/THREAD_N))
sgemm_adaptive_unified_opt(const float* __restrict__ A, 
                           const float* __restrict__ B, 
                           float* __restrict__ C, 
                           int M, int N, int K) {

    constexpr int BLOCK_M = TILE_M / THREAD_M;
    constexpr int BLOCK_N = TILE_N / THREAD_N;
    constexpr int NUM_THREADS = BLOCK_M * BLOCK_N;

    constexpr int LOADS_PER_THREAD_A = (TILE_M * TILE_K) / (NUM_THREADS * 4);
    constexpr int LOADS_PER_THREAD_B = (TILE_N * TILE_K) / (NUM_THREADS * 4);
    constexpr int A_VEC_K = TILE_K / 4; 
    constexpr int B_VEC_K = TILE_K / 4; 
    constexpr int B_VEC_N = TILE_N / 4;

    __shared__ float As[2][TILE_K][TILE_M + SMEM_PAD_M];
    __shared__ float Bs[2][TILE_K][TILE_N + SMEM_PAD_N];

    int bx = blockIdx.x; int by = blockIdx.y;
    int tx = threadIdx.x; int ty = threadIdx.y;
    int tid = ty * BLOCK_N + tx;

    float accum[THREAD_M][THREAD_N] = {0.0f};
    
    float4 load_reg_A[LOADS_PER_THREAD_A];
    float4 load_reg_B[LOADS_PER_THREAD_B];

    const float* A_ptr_base = A + (by * TILE_M) * K;
    const float* B_ptr_base = IS_B_TRANSPOSED ? (B + (bx * TILE_N) * K) : (B + bx * TILE_N);

    {
        #pragma unroll
        for (int i = 0; i < LOADS_PER_THREAD_A; ++i) {
            int vec_id = tid + i * NUM_THREADS;
            int row = vec_id / A_VEC_K;
            int col = (vec_id % A_VEC_K) * 4;
            int global_row = by * TILE_M + row;
            
            if (global_row < M && col + 3 < K) {
                load_reg_A[i] = *reinterpret_cast<const float4*>(A_ptr_base + row * K + col);
            } else {
                load_reg_A[i] = {0.0f, 0.0f, 0.0f, 0.0f};
                for(int x=0; x<4; ++x) if(global_row < M && col+x < K) 
                    ((float*)&load_reg_A[i])[x] = (A_ptr_base + row * K + col)[x];
            }
        }

        #pragma unroll
        for (int i = 0; i < LOADS_PER_THREAD_B; ++i) {
            int vec_id = tid + i * NUM_THREADS;
            if (IS_B_TRANSPOSED) {
                int row = vec_id / B_VEC_K;
                int col = (vec_id % B_VEC_K) * 4;
                int global_row = bx * TILE_N + row;
                
                if (global_row < N && col + 3 < K) {
                    load_reg_B[i] = *reinterpret_cast<const float4*>(B_ptr_base + row * K + col);
                } else {
                    load_reg_B[i] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for(int x=0; x<4; ++x) if(global_row < N && col+x < K)
                         ((float*)&load_reg_B[i])[x] = (B_ptr_base + row * K + col)[x];
                }
            } else {
                int row = vec_id / B_VEC_N; 
                int col = (vec_id % B_VEC_N) * 4; 
                int global_col = bx * TILE_N + col;
                const float* ptr = B + row * N + global_col; 

                if (row < K && global_col + 3 < N) {
                    load_reg_B[i] = *reinterpret_cast<const float4*>(ptr);
                } else {
                    load_reg_B[i] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for(int x=0; x<4; ++x) if(row < K && global_col+x < N)
                         ((float*)&load_reg_B[i])[x] = ptr[x];
                }
            }
        }
    }

    int num_tiles = (K + TILE_K - 1) / TILE_K;
    int write_idx = 0;

    for (int k = 0; k < num_tiles; ++k) {
        #pragma unroll
        for (int i = 0; i < LOADS_PER_THREAD_A; ++i) {
            int vec_id = tid + i * NUM_THREADS;
            int row = vec_id / A_VEC_K;
            int col = (vec_id % A_VEC_K) * 4;
            
            As[write_idx][col + 0][row] = load_reg_A[i].x;
            As[write_idx][col + 1][row] = load_reg_A[i].y;
            As[write_idx][col + 2][row] = load_reg_A[i].z;
            As[write_idx][col + 3][row] = load_reg_A[i].w;
        }

        #pragma unroll
        for (int i = 0; i < LOADS_PER_THREAD_B; ++i) {
            int vec_id = tid + i * NUM_THREADS;
            if (IS_B_TRANSPOSED) {
                int row = vec_id / B_VEC_K; 
                int col = (vec_id % B_VEC_K) * 4;

                Bs[write_idx][col + 0][row] = load_reg_B[i].x;
                Bs[write_idx][col + 1][row] = load_reg_B[i].y;
                Bs[write_idx][col + 2][row] = load_reg_B[i].z;
                Bs[write_idx][col + 3][row] = load_reg_B[i].w;
            } else {
                int row = vec_id / B_VEC_N;
                int col = (vec_id % B_VEC_N) * 4;

                Bs[write_idx][row][col + 0] = load_reg_B[i].x;
                Bs[write_idx][row][col + 1] = load_reg_B[i].y;
                Bs[write_idx][row][col + 2] = load_reg_B[i].z;
                Bs[write_idx][row][col + 3] = load_reg_B[i].w;
            }
        }

        __syncthreads();
        int read_idx = write_idx; 
        write_idx ^= 1; 

        if (k < num_tiles - 1) {
            #pragma unroll
            for (int i = 0; i < LOADS_PER_THREAD_A; ++i) {
                int vec_id = tid + i * NUM_THREADS;
                int row = vec_id / A_VEC_K;
                int col = (vec_id % A_VEC_K) * 4;
                int global_row = by * TILE_M + row;
                int next_k_col = (k + 1) * TILE_K + col;
                
                if (global_row < M && next_k_col + 3 < K) {
                    load_reg_A[i] = *reinterpret_cast<const float4*>(A_ptr_base + row * K + next_k_col);
                } else {
                    load_reg_A[i] = {0.0f,0.0f,0.0f,0.0f};
                    for(int x=0; x<4; ++x) if(global_row < M && next_k_col+x < K) 
                        ((float*)&load_reg_A[i])[x] = (A_ptr_base + row * K + next_k_col)[x];
                }
            }

            #pragma unroll
            for (int i = 0; i < LOADS_PER_THREAD_B; ++i) {
                int vec_id = tid + i * NUM_THREADS;
                if (IS_B_TRANSPOSED) {
                    int row = vec_id / B_VEC_K;
                    int col = (vec_id % B_VEC_K) * 4;
                    int global_row = bx * TILE_N + row;
                    int next_k_col = (k + 1) * TILE_K + col;

                    if (global_row < N && next_k_col + 3 < K) 
                        load_reg_B[i] = *reinterpret_cast<const float4*>(B_ptr_base + row * K + next_k_col);
                    else {
                        load_reg_B[i] = {0.0f,0.0f,0.0f,0.0f};
                        for(int x=0; x<4; ++x) if(global_row < N && next_k_col+x < K) 
                             ((float*)&load_reg_B[i])[x] = (B_ptr_base + row * K + next_k_col)[x];
                    }
                } else {
                    int row = vec_id / B_VEC_N;
                    int col = (vec_id % B_VEC_N) * 4;
                    int next_k_row = (k + 1) * TILE_K + row;
                    int global_col = bx * TILE_N + col;
                    const float* ptr = B + next_k_row * N + global_col;

                    if (next_k_row < K && global_col + 3 < N) 
                        load_reg_B[i] = *reinterpret_cast<const float4*>(ptr);
                    else {
                        load_reg_B[i] = {0.0f,0.0f,0.0f,0.0f};
                        for(int x=0; x<4; ++x) if(next_k_row < K && global_col+x < N) 
                            ((float*)&load_reg_B[i])[x] = ptr[x];
                    }
                }
            }
        }

        #pragma unroll
        for (int ki = 0; ki < TILE_K; ++ki) {
            float a_frag[THREAD_M];
            float b_frag[THREAD_N];
            
            #pragma unroll
            for (int i = 0; i < THREAD_M; ++i) 
                a_frag[i] = As[read_idx][ki][ty * THREAD_M + i];
            
            #pragma unroll
            for (int i = 0; i < THREAD_N; ++i) 
                b_frag[i] = Bs[read_idx][ki][tx * THREAD_N + i];
            
            #pragma unroll
            for (int i = 0; i < THREAD_M; ++i) 
                #pragma unroll
                for (int j = 0; j < THREAD_N; ++j) 
                    accum[i][j] += a_frag[i] * b_frag[j];
        }
        __syncthreads();
    }

    int global_c_row = by * TILE_M + ty * THREAD_M;
    int global_c_col = bx * TILE_N + tx * THREAD_N;

    #pragma unroll
    for (int i = 0; i < THREAD_M; ++i) {
        int current_row = global_c_row + i;
        
        if (current_row < M) {
            float* C_row_ptr = C + current_row * N;
            int current_col = global_c_col;

            if (current_col + 3 < N) {
                float4 result_vec;
                result_vec.x = accum[i][0];
                result_vec.y = accum[i][1];
                result_vec.z = accum[i][2];
                result_vec.w = accum[i][3];
                
                *reinterpret_cast<float4*>(&C_row_ptr[current_col]) = result_vec;
                
            } else {
                for (int j = 0; j < THREAD_N; ++j) {
                     if (current_col + j < N) {
                         C_row_ptr[current_col + j] = accum[i][j];
                     }
                }
            }
        }
    }
}

template<int TILE_M, int TILE_N, int TILE_K, int THREAD_M, int THREAD_N>
__global__ void __launch_bounds__((TILE_M/THREAD_M) * (TILE_N/THREAD_N))
sgemm_grouped_adaptive_opt(const float* __restrict__ A_packed,
                           float** __restrict__ B_ptrs,
                           float* __restrict__ C_packed,
                           const int* __restrict__ expert_offsets,
                           const int* __restrict__ expert_counts,
                           int K, int N) {
    
    constexpr int BLOCK_M = TILE_M / THREAD_M;
    constexpr int BLOCK_N = TILE_N / THREAD_N;
    constexpr int NUM_THREADS = BLOCK_M * BLOCK_N;

    int expert = blockIdx.z;
    int M_e = expert_counts[expert];
    if (M_e <= 0) return;
    int by = blockIdx.y;
    if (by * TILE_M >= M_e) return;
    int bx = blockIdx.x;

    constexpr int LOADS_PER_THREAD_A = (TILE_M * TILE_K) / (NUM_THREADS * 4);
    constexpr int LOADS_PER_THREAD_B = (TILE_N * TILE_K) / (NUM_THREADS * 4);
    constexpr int A_VEC_K = TILE_K / 4; 
    constexpr int B_VEC_K = TILE_K / 4; 

    __shared__ float As[2][TILE_K][TILE_M + SMEM_PAD_M];
    __shared__ float Bs[2][TILE_K][TILE_N + SMEM_PAD_N];

    int tx = threadIdx.x; int ty = threadIdx.y;
    int tid = ty * BLOCK_N + tx;

    float accum[THREAD_M][THREAD_N] = {0.0f};
    float4 load_reg_A[LOADS_PER_THREAD_A];
    float4 load_reg_B[LOADS_PER_THREAD_B];

    int offset = expert_offsets[expert];
    const float* A_ptr_base = A_packed + (size_t)offset * K + (by * TILE_M) * K;
    const float* B_ptr_base = B_ptrs[expert] + (bx * TILE_N) * K;

    {
        #pragma unroll
        for (int i = 0; i < LOADS_PER_THREAD_A; ++i) {
            int vec_id = tid + i * NUM_THREADS;
            int row = vec_id / A_VEC_K;
            int col = (vec_id % A_VEC_K) * 4;
            int global_row = by * TILE_M + row;

            if (global_row < M_e && col + 3 < K) {
                load_reg_A[i] = *reinterpret_cast<const float4*>(A_ptr_base + row * K + col);
            } else {
                load_reg_A[i] = {0.0f, 0.0f, 0.0f, 0.0f};
                for(int x=0; x<4; ++x) if(global_row < M_e && col+x < K) 
                    ((float*)&load_reg_A[i])[x] = (A_ptr_base + row * K + col)[x];
            }
        }

        #pragma unroll
        for (int i = 0; i < LOADS_PER_THREAD_B; ++i) {
            int vec_id = tid + i * NUM_THREADS;
            int row = vec_id / B_VEC_K;
            int col = (vec_id % B_VEC_K) * 4;
            int global_row = bx * TILE_N + row;

            if (global_row < N && col + 3 < K) {
                load_reg_B[i] = *reinterpret_cast<const float4*>(B_ptr_base + row * K + col);
            } else {
                load_reg_B[i] = {0.0f, 0.0f, 0.0f, 0.0f};
                for(int x=0; x<4; ++x) if(global_row < N && col+x < K)
                        ((float*)&load_reg_B[i])[x] = (B_ptr_base + row * K + col)[x];
            }
        }
    }

    int num_tiles = (K + TILE_K - 1) / TILE_K;
    int write_idx = 0;

    for (int k = 0; k < num_tiles; ++k) {
        #pragma unroll
        for (int i = 0; i < LOADS_PER_THREAD_A; ++i) {
            int vec_id = tid + i * NUM_THREADS;
            int row = vec_id / A_VEC_K;
            int col = (vec_id % A_VEC_K) * 4;
            As[write_idx][col + 0][row] = load_reg_A[i].x;
            As[write_idx][col + 1][row] = load_reg_A[i].y;
            As[write_idx][col + 2][row] = load_reg_A[i].z;
            As[write_idx][col + 3][row] = load_reg_A[i].w;
        }

        #pragma unroll
        for (int i = 0; i < LOADS_PER_THREAD_B; ++i) {
            int vec_id = tid + i * NUM_THREADS;
            int row = vec_id / B_VEC_K; 
            int col = (vec_id % B_VEC_K) * 4;
            Bs[write_idx][col + 0][row] = load_reg_B[i].x;
            Bs[write_idx][col + 1][row] = load_reg_B[i].y;
            Bs[write_idx][col + 2][row] = load_reg_B[i].z;
            Bs[write_idx][col + 3][row] = load_reg_B[i].w;
        }

        __syncthreads();
        int read_idx = write_idx; 
        write_idx ^= 1; 

        if (k < num_tiles - 1) {
            #pragma unroll
            for (int i = 0; i < LOADS_PER_THREAD_A; ++i) {
                int vec_id = tid + i * NUM_THREADS;
                int row = vec_id / A_VEC_K;
                int col = (vec_id % A_VEC_K) * 4;
                int global_row = by * TILE_M + row;
                int next_k_col = (k + 1) * TILE_K + col;

                if (global_row < M_e && next_k_col + 3 < K) {
                    load_reg_A[i] = *reinterpret_cast<const float4*>(A_ptr_base + row * K + next_k_col);
                } else {
                    load_reg_A[i] = {0.0f,0.0f,0.0f,0.0f};
                    for(int x=0; x<4; ++x) if(global_row < M_e && next_k_col+x < K) 
                        ((float*)&load_reg_A[i])[x] = (A_ptr_base + row * K + next_k_col)[x];
                }
            }

            #pragma unroll
            for (int i = 0; i < LOADS_PER_THREAD_B; ++i) {
                int vec_id = tid + i * NUM_THREADS;
                int row = vec_id / B_VEC_K;
                int col = (vec_id % B_VEC_K) * 4;
                int global_row = bx * TILE_N + row;
                int next_k_col = (k + 1) * TILE_K + col;

                if (global_row < N && next_k_col + 3 < K) 
                    load_reg_B[i] = *reinterpret_cast<const float4*>(B_ptr_base + row * K + next_k_col);
                else {
                    load_reg_B[i] = {0.0f,0.0f,0.0f,0.0f};
                    for(int x=0; x<4; ++x) if(global_row < N && next_k_col+x < K) 
                        ((float*)&load_reg_B[i])[x] = (B_ptr_base + row * K + next_k_col)[x];
                }
            }
        }

        #pragma unroll
        for (int ki = 0; ki < TILE_K; ++ki) {
            float a_frag[THREAD_M];
            float b_frag[THREAD_N];
            #pragma unroll
            for (int i = 0; i < THREAD_M; ++i) a_frag[i] = As[read_idx][ki][ty * THREAD_M + i];
            #pragma unroll
            for (int i = 0; i < THREAD_N; ++i) b_frag[i] = Bs[read_idx][ki][tx * THREAD_N + i];
            #pragma unroll
            for (int i = 0; i < THREAD_M; ++i) 
                #pragma unroll
                for (int j = 0; j < THREAD_N; ++j) 
                    accum[i][j] += a_frag[i] * b_frag[j];
        }
        __syncthreads();
    }

    int global_c_row = by * TILE_M + ty * THREAD_M;
    int global_c_col = bx * TILE_N + tx * THREAD_N;
    
    float* C_expert_base = C_packed + (size_t)offset * N;

    #pragma unroll
    for (int i = 0; i < THREAD_M; ++i) {
        int current_row = global_c_row + i;

        if (current_row < M_e) {
            
            float* C_row_ptr = C_expert_base + (size_t)current_row * N;
            int current_col = global_c_col;

            if (current_col + 3 < N) {
                float4 result_vec;
                result_vec.x = accum[i][0];
                result_vec.y = accum[i][1];
                result_vec.z = accum[i][2];
                result_vec.w = accum[i][3];

                *reinterpret_cast<float4*>(&C_row_ptr[current_col]) = result_vec;
            } 
            else {
                for (int j = 0; j < THREAD_N; ++j) {
                    if (current_col + j < N) {
                        C_row_ptr[current_col + j] = accum[i][j];
                    }
                }
            }
        }
    }
}

template<int TILE_M, int TILE_N, int TILE_K, int THREAD_M, int THREAD_N>
__global__ void __launch_bounds__((TILE_M/THREAD_M) * (TILE_N/THREAD_N))
sgemm_grouped_double_fused_gate_up(
                           const float* __restrict__ A_packed,
                           float** __restrict__ B_gate_ptrs,  
                           float** __restrict__ B_up_ptrs,    
                           float* __restrict__ C_packed,      
                           const int* __restrict__ expert_offsets,
                           const int* __restrict__ expert_counts,
                           int K, int N) {
    
    constexpr int BLOCK_M = TILE_M / THREAD_M;
    constexpr int BLOCK_N = TILE_N / THREAD_N;
    constexpr int NUM_THREADS = BLOCK_M * BLOCK_N;

    int expert = blockIdx.z;
    int M_e = expert_counts[expert];
    if (M_e <= 0) return;
    int by = blockIdx.y;
    if (by * TILE_M >= M_e) return;
    int bx = blockIdx.x;

    constexpr int LOADS_PER_THREAD_A = (TILE_M * TILE_K) / (NUM_THREADS * 4);
    constexpr int LOADS_PER_THREAD_B = (TILE_N * TILE_K) / (NUM_THREADS * 4);
    constexpr int A_VEC_K = TILE_K / 4; 
    constexpr int B_VEC_K = TILE_K / 4; 

    __shared__ float As[2][TILE_K][TILE_M + SMEM_PAD_M];
    __shared__ float Bs_gate[2][TILE_K][TILE_N + SMEM_PAD_N];
    __shared__ float Bs_up[2][TILE_K][TILE_N + SMEM_PAD_N];

    int tx = threadIdx.x; int ty = threadIdx.y;
    int tid = ty * BLOCK_N + tx;

    float accum_gate[THREAD_M][THREAD_N] = {0.0f};
    float accum_up[THREAD_M][THREAD_N] = {0.0f};

    float4 load_reg_A[LOADS_PER_THREAD_A];
    float4 load_reg_B_gate[LOADS_PER_THREAD_B];
    float4 load_reg_B_up[LOADS_PER_THREAD_B];

    int A_row_idx[LOADS_PER_THREAD_A];
    int A_col_idx[LOADS_PER_THREAD_A];
    int B_row_idx[LOADS_PER_THREAD_B];
    int B_col_idx[LOADS_PER_THREAD_B];

    #pragma unroll
    for (int i = 0; i < LOADS_PER_THREAD_A; ++i) {
        int vec_id = tid + i * NUM_THREADS;
        A_row_idx[i] = vec_id / A_VEC_K;
        A_col_idx[i] = (vec_id % A_VEC_K) * 4;
    }
    #pragma unroll
    for (int i = 0; i < LOADS_PER_THREAD_B; ++i) {
        int vec_id = tid + i * NUM_THREADS;
        B_row_idx[i] = vec_id / B_VEC_K;
        B_col_idx[i] = (vec_id % B_VEC_K) * 4;
    }

    int offset = expert_offsets[expert];
    const float* curr_A_ptr = A_packed + (size_t)offset * K + (by * TILE_M) * K;
    const float* curr_B_gate_ptr = B_gate_ptrs[expert] + (bx * TILE_N) * K;
    const float* curr_B_up_ptr = B_up_ptrs[expert] + (bx * TILE_N) * K;

    {
        #pragma unroll
        for (int i = 0; i < LOADS_PER_THREAD_A; ++i) {
            int row = A_row_idx[i];
            int col = A_col_idx[i];
            int global_row = by * TILE_M + row;
            if (global_row < M_e && col + 3 < K) 
                load_reg_A[i] = *reinterpret_cast<const float4*>(curr_A_ptr + row * K + col);
            else {
                load_reg_A[i] = {0.0f, 0.0f, 0.0f, 0.0f};
                for(int x=0; x<4; ++x) if(global_row < M_e && col+x < K) 
                    ((float*)&load_reg_A[i])[x] = (curr_A_ptr + row * K + col)[x];
            }
        }
        #pragma unroll
        for (int i = 0; i < LOADS_PER_THREAD_B; ++i) {
            int row = B_row_idx[i];
            int col = B_col_idx[i];
            int global_row = bx * TILE_N + row;
            if (global_row < N && col + 3 < K) 
                load_reg_B_gate[i] = *reinterpret_cast<const float4*>(curr_B_gate_ptr + row * K + col);
            else {
                load_reg_B_gate[i] = {0.0f, 0.0f, 0.0f, 0.0f};
                for(int x=0; x<4; ++x) if(global_row < N && col+x < K)
                        ((float*)&load_reg_B_gate[i])[x] = (curr_B_gate_ptr + row * K + col)[x];
            }
        }
        #pragma unroll
        for (int i = 0; i < LOADS_PER_THREAD_B; ++i) {
            int row = B_row_idx[i];
            int col = B_col_idx[i];
            int global_row = bx * TILE_N + row;
            if (global_row < N && col + 3 < K) 
                load_reg_B_up[i] = *reinterpret_cast<const float4*>(curr_B_up_ptr + row * K + col);
            else {
                load_reg_B_up[i] = {0.0f, 0.0f, 0.0f, 0.0f};
                for(int x=0; x<4; ++x) if(global_row < N && col+x < K)
                        ((float*)&load_reg_B_up[i])[x] = (curr_B_up_ptr + row * K + col)[x];
            }
        }
    }

    int num_tiles = (K + TILE_K - 1) / TILE_K;
    int write_idx = 0;
    int current_k_start = 0;

    for (int k = 0; k < num_tiles; ++k) {
        #pragma unroll
        for (int i = 0; i < LOADS_PER_THREAD_A; ++i) {
            int row = A_row_idx[i];
            int col = A_col_idx[i];
            As[write_idx][col + 0][row] = load_reg_A[i].x;
            As[write_idx][col + 1][row] = load_reg_A[i].y;
            As[write_idx][col + 2][row] = load_reg_A[i].z;
            As[write_idx][col + 3][row] = load_reg_A[i].w;
        }
        #pragma unroll
        for (int i = 0; i < LOADS_PER_THREAD_B; ++i) {
            int row = B_row_idx[i];
            int col = B_col_idx[i];
            Bs_gate[write_idx][col + 0][row] = load_reg_B_gate[i].x;
            Bs_gate[write_idx][col + 1][row] = load_reg_B_gate[i].y;
            Bs_gate[write_idx][col + 2][row] = load_reg_B_gate[i].z;
            Bs_gate[write_idx][col + 3][row] = load_reg_B_gate[i].w;
            
            Bs_up[write_idx][col + 0][row] = load_reg_B_up[i].x;
            Bs_up[write_idx][col + 1][row] = load_reg_B_up[i].y;
            Bs_up[write_idx][col + 2][row] = load_reg_B_up[i].z;
            Bs_up[write_idx][col + 3][row] = load_reg_B_up[i].w;
        }

        __syncthreads();
        int read_idx = write_idx; 
        write_idx ^= 1; 

        if (k < num_tiles - 1) {
            curr_A_ptr += TILE_K;
            curr_B_gate_ptr += TILE_K;
            curr_B_up_ptr += TILE_K;
            current_k_start += TILE_K;

            #pragma unroll
            for (int i = 0; i < LOADS_PER_THREAD_A; ++i) {
                int row = A_row_idx[i];
                int col = A_col_idx[i];
                int global_row = by * TILE_M + row;
                if (global_row < M_e && (current_k_start + col) + 3 < K) 
                    load_reg_A[i] = *reinterpret_cast<const float4*>(curr_A_ptr + row * K + col);
                else {
                    load_reg_A[i] = {0.0f,0.0f,0.0f,0.0f};
                    for(int x=0; x<4; ++x) if(global_row < M_e && (current_k_start + col)+x < K) 
                        ((float*)&load_reg_A[i])[x] = (curr_A_ptr + row * K + col)[x];
                }
            }
            #pragma unroll
            for (int i = 0; i < LOADS_PER_THREAD_B; ++i) {
                int row = B_row_idx[i];
                int col = B_col_idx[i];
                int global_row = bx * TILE_N + row;
                if (global_row < N && (current_k_start + col) + 3 < K) 
                    load_reg_B_gate[i] = *reinterpret_cast<const float4*>(curr_B_gate_ptr + row * K + col);
                else {
                    load_reg_B_gate[i] = {0.0f,0.0f,0.0f,0.0f};
                    for(int x=0; x<4; ++x) if(global_row < N && (current_k_start + col)+x < K) 
                         ((float*)&load_reg_B_gate[i])[x] = (curr_B_gate_ptr + row * K + col)[x];
                }
            }
            #pragma unroll
            for (int i = 0; i < LOADS_PER_THREAD_B; ++i) {
                int row = B_row_idx[i];
                int col = B_col_idx[i];
                int global_row = bx * TILE_N + row;
                if (global_row < N && (current_k_start + col) + 3 < K) 
                    load_reg_B_up[i] = *reinterpret_cast<const float4*>(curr_B_up_ptr + row * K + col);
                else {
                    load_reg_B_up[i] = {0.0f,0.0f,0.0f,0.0f};
                    for(int x=0; x<4; ++x) if(global_row < N && (current_k_start + col)+x < K) 
                         ((float*)&load_reg_B_up[i])[x] = (curr_B_up_ptr + row * K + col)[x];
                }
            }
        }

        #pragma unroll
        for (int ki = 0; ki < TILE_K; ++ki) {
            float4 a_vec[2];
            float4 b_gate_vec;
            float4 b_up_vec;

            a_vec[0] = *reinterpret_cast<const float4*>(&As[read_idx][ki][ty * THREAD_M]);
            a_vec[1] = *reinterpret_cast<const float4*>(&As[read_idx][ki][ty * THREAD_M + 4]);
            float* a_frag = reinterpret_cast<float*>(a_vec);

            b_gate_vec = *reinterpret_cast<const float4*>(&Bs_gate[read_idx][ki][tx * THREAD_N]);
            float* b_gate_frag = reinterpret_cast<float*>(&b_gate_vec);

            b_up_vec = *reinterpret_cast<const float4*>(&Bs_up[read_idx][ki][tx * THREAD_N]);
            float* b_up_frag = reinterpret_cast<float*>(&b_up_vec);
            
            #pragma unroll
            for (int i = 0; i < THREAD_M; ++i) 
                #pragma unroll
                for (int j = 0; j < THREAD_N; ++j) 
                    accum_gate[i][j] += a_frag[i] * b_gate_frag[j];

            #pragma unroll
            for (int i = 0; i < THREAD_M; ++i) 
                #pragma unroll
                for (int j = 0; j < THREAD_N; ++j) 
                    accum_up[i][j] += a_frag[i] * b_up_frag[j];
        }
        __syncthreads();
    }

    int global_c_row = by * TILE_M + ty * THREAD_M;
    int global_c_col = bx * TILE_N + tx * THREAD_N;
    
    float* C_expert_base = C_packed + (size_t)offset * N;

    #pragma unroll
    for (int i = 0; i < THREAD_M; ++i) {
        int current_row = global_c_row + i;
        if (current_row < M_e) {
            float* C_row_ptr = C_expert_base + (size_t)current_row * N;
            int current_col = global_c_col;

            if (current_col + 3 < N) {
                float4 result_vec;
                
                float g0 = accum_gate[i][0];
                float sig0 = 1.0f / (1.0f + expf(-g0));
                result_vec.x = accum_up[i][0] * (g0 * sig0);

                float g1 = accum_gate[i][1];
                float sig1 = 1.0f / (1.0f + expf(-g1));
                result_vec.y = accum_up[i][1] * (g1 * sig1);

                float g2 = accum_gate[i][2];
                float sig2 = 1.0f / (1.0f + expf(-g2));
                result_vec.z = accum_up[i][2] * (g2 * sig2);

                float g3 = accum_gate[i][3];
                float sig3 = 1.0f / (1.0f + expf(-g3));
                result_vec.w = accum_up[i][3] * (g3 * sig3);

                *reinterpret_cast<float4*>(&C_row_ptr[current_col]) = result_vec;
            } 
            else {
                for (int j = 0; j < THREAD_N; ++j) {
                    if (current_col + j < N) {
                        float gate_val = accum_gate[i][j];
                        float up_val = accum_up[i][j];
                        float sig_val = 1.0f / (1.0f + expf(-gate_val));
                        C_row_ptr[current_col + j] = up_val * (gate_val * sig_val);
                    }
                }
            }
        }
    }
}

template<int TILE_M, int TILE_N, int TILE_K, int THREAD_M, int THREAD_N>
__global__ void __launch_bounds__((TILE_M/THREAD_M) * (TILE_N/THREAD_N))
sgemm_double_fused_gate_up_dense(
                           const float* __restrict__ A,
                           const float* __restrict__ B_gate,
                           const float* __restrict__ B_up,
                           float* __restrict__ C,
                           int M, int N, int K) {
    
    constexpr int BLOCK_M = TILE_M / THREAD_M;
    constexpr int BLOCK_N = TILE_N / THREAD_N;
    constexpr int NUM_THREADS = BLOCK_M * BLOCK_N;

    constexpr int LOADS_PER_THREAD_A = (TILE_M * TILE_K) / (NUM_THREADS * 4);
    constexpr int LOADS_PER_THREAD_B = (TILE_N * TILE_K) / (NUM_THREADS * 4);
    constexpr int A_VEC_K = TILE_K / 4; 
    constexpr int B_VEC_K = TILE_K / 4; 

    __shared__ float As[2][TILE_K][TILE_M + 4];
    __shared__ float Bs_gate[2][TILE_K][TILE_N + 4];
    __shared__ float Bs_up[2][TILE_K][TILE_N + 4];

    int bx = blockIdx.x; int by = blockIdx.y;
    int tx = threadIdx.x; int ty = threadIdx.y;
    int tid = ty * BLOCK_N + tx;

    float accum_gate[THREAD_M][THREAD_N] = {0.0f};
    float accum_up[THREAD_M][THREAD_N] = {0.0f};

    float4 load_reg_A[LOADS_PER_THREAD_A];
    float4 load_reg_B_gate[LOADS_PER_THREAD_B];
    float4 load_reg_B_up[LOADS_PER_THREAD_B];

    const float* A_ptr_base = A + (by * TILE_M) * K;
    const float* B_gate_ptr_base = B_gate + (bx * TILE_N) * K;
    const float* B_up_ptr_base = B_up + (bx * TILE_N) * K;

    int A_row_idx[LOADS_PER_THREAD_A];
    int A_col_idx[LOADS_PER_THREAD_A];
    int B_row_idx[LOADS_PER_THREAD_B];
    int B_col_idx[LOADS_PER_THREAD_B];

    #pragma unroll
    for (int i = 0; i < LOADS_PER_THREAD_A; ++i) {
        int vec_id = tid + i * NUM_THREADS;
        A_row_idx[i] = vec_id / A_VEC_K;
        A_col_idx[i] = (vec_id % A_VEC_K) * 4;
    }
    #pragma unroll
    for (int i = 0; i < LOADS_PER_THREAD_B; ++i) {
        int vec_id = tid + i * NUM_THREADS;
        B_row_idx[i] = vec_id / B_VEC_K;
        B_col_idx[i] = (vec_id % B_VEC_K) * 4;
    }

    const float* curr_A_ptr = A_ptr_base;
    const float* curr_B_gate_ptr = B_gate_ptr_base;
    const float* curr_B_up_ptr = B_up_ptr_base;

    {
        #pragma unroll
        for (int i = 0; i < LOADS_PER_THREAD_A; ++i) {
            int row = A_row_idx[i];
            int col = A_col_idx[i];
            int global_row = by * TILE_M + row;
            if (global_row < M && col + 3 < K) 
                load_reg_A[i] = *reinterpret_cast<const float4*>(curr_A_ptr + row * K + col);
            else {
                load_reg_A[i] = {0.0f};
                for(int x=0; x<4; ++x) if(global_row < M && col+x < K) 
                    ((float*)&load_reg_A[i])[x] = (curr_A_ptr + row * K + col)[x];
            }
        }
        #pragma unroll
        for (int i = 0; i < LOADS_PER_THREAD_B; ++i) {
            int row = B_row_idx[i];
            int col = B_col_idx[i];
            int global_row = bx * TILE_N + row;
            if (global_row < N && col + 3 < K) {
                load_reg_B_gate[i] = *reinterpret_cast<const float4*>(curr_B_gate_ptr + row * K + col);
                load_reg_B_up[i] = *reinterpret_cast<const float4*>(curr_B_up_ptr + row * K + col);
            } else {
                load_reg_B_gate[i] = {0.0f};
                load_reg_B_up[i] = {0.0f};
                for(int x=0; x<4; ++x) if(global_row < N && col+x < K) {
                    ((float*)&load_reg_B_gate[i])[x] = (curr_B_gate_ptr + row * K + col)[x];
                    ((float*)&load_reg_B_up[i])[x] = (curr_B_up_ptr + row * K + col)[x];
                }
            }
        }
    }

    int num_tiles = (K + TILE_K - 1) / TILE_K;
    int write_idx = 0;
    int current_k_start = 0;

    for (int k = 0; k < num_tiles; ++k) {
        #pragma unroll
        for (int i = 0; i < LOADS_PER_THREAD_A; ++i) {
            int row = A_row_idx[i];
            int col = A_col_idx[i];
            As[write_idx][col + 0][row] = load_reg_A[i].x;
            As[write_idx][col + 1][row] = load_reg_A[i].y;
            As[write_idx][col + 2][row] = load_reg_A[i].z;
            As[write_idx][col + 3][row] = load_reg_A[i].w;
        }
        #pragma unroll
        for (int i = 0; i < LOADS_PER_THREAD_B; ++i) {
            int row = B_row_idx[i];
            int col = B_col_idx[i];
            Bs_gate[write_idx][col + 0][row] = load_reg_B_gate[i].x;
            Bs_gate[write_idx][col + 1][row] = load_reg_B_gate[i].y;
            Bs_gate[write_idx][col + 2][row] = load_reg_B_gate[i].z;
            Bs_gate[write_idx][col + 3][row] = load_reg_B_gate[i].w;
            
            Bs_up[write_idx][col + 0][row] = load_reg_B_up[i].x;
            Bs_up[write_idx][col + 1][row] = load_reg_B_up[i].y;
            Bs_up[write_idx][col + 2][row] = load_reg_B_up[i].z;
            Bs_up[write_idx][col + 3][row] = load_reg_B_up[i].w;
        }

        __syncthreads();
        int read_idx = write_idx; 
        write_idx ^= 1; 

        if (k < num_tiles - 1) {
            curr_A_ptr += TILE_K;
            curr_B_gate_ptr += TILE_K;
            curr_B_up_ptr += TILE_K;
            current_k_start += TILE_K;

            #pragma unroll
            for (int i = 0; i < LOADS_PER_THREAD_A; ++i) {
                int row = A_row_idx[i];
                int col = A_col_idx[i];
                int global_row = by * TILE_M + row;
                if (global_row < M && (current_k_start + col) + 3 < K) 
                    load_reg_A[i] = *reinterpret_cast<const float4*>(curr_A_ptr + row * K + col);
                else {
                    load_reg_A[i] = {0.0f};
                    for(int x=0; x<4; ++x) if(global_row < M && (current_k_start + col)+x < K) 
                        ((float*)&load_reg_A[i])[x] = (curr_A_ptr + row * K + col)[x];
                }
            }
            #pragma unroll
            for (int i = 0; i < LOADS_PER_THREAD_B; ++i) {
                int row = B_row_idx[i];
                int col = B_col_idx[i];
                int global_row = bx * TILE_N + row;
                if (global_row < N && (current_k_start + col) + 3 < K) {
                    load_reg_B_gate[i] = *reinterpret_cast<const float4*>(curr_B_gate_ptr + row * K + col);
                    load_reg_B_up[i] = *reinterpret_cast<const float4*>(curr_B_up_ptr + row * K + col);
                } else {
                    load_reg_B_gate[i] = {0.0f};
                    load_reg_B_up[i] = {0.0f};
                    for(int x=0; x<4; ++x) if(global_row < N && (current_k_start + col)+x < K) {
                         ((float*)&load_reg_B_gate[i])[x] = (curr_B_gate_ptr + row * K + col)[x];
                         ((float*)&load_reg_B_up[i])[x] = (curr_B_up_ptr + row * K + col)[x];
                    }
                }
            }
        }

        #pragma unroll
        for (int ki = 0; ki < TILE_K; ++ki) {
            float4 a_vec[2];
            float4 b_gate_vec;
            float4 b_up_vec;

            a_vec[0] = *reinterpret_cast<const float4*>(&As[read_idx][ki][ty * THREAD_M]);
            a_vec[1] = *reinterpret_cast<const float4*>(&As[read_idx][ki][ty * THREAD_M + 4]);
            float* a_frag = reinterpret_cast<float*>(a_vec);

            b_gate_vec = *reinterpret_cast<const float4*>(&Bs_gate[read_idx][ki][tx * THREAD_N]);
            float* b_gate_frag = reinterpret_cast<float*>(&b_gate_vec);

            b_up_vec = *reinterpret_cast<const float4*>(&Bs_up[read_idx][ki][tx * THREAD_N]);
            float* b_up_frag = reinterpret_cast<float*>(&b_up_vec);
            
            #pragma unroll
            for (int i = 0; i < THREAD_M; ++i) 
                #pragma unroll
                for (int j = 0; j < THREAD_N; ++j) {
                    accum_gate[i][j] += a_frag[i] * b_gate_frag[j];
                    accum_up[i][j] += a_frag[i] * b_up_frag[j];
                }
        }
        __syncthreads();
    }

    int global_c_row = by * TILE_M + ty * THREAD_M;
    int global_c_col = bx * TILE_N + tx * THREAD_N;
    
    #pragma unroll
    for (int i = 0; i < THREAD_M; ++i) {
        int current_row = global_c_row + i;
        if (current_row < M) {
            float* C_row_ptr = C + current_row * N;
            int current_col = global_c_col;

            if (current_col + 3 < N) {
                float4 result_vec;
                float g0 = accum_gate[i][0]; float sig0 = 1.0f / (1.0f + expf(-g0));
                result_vec.x = accum_up[i][0] * (g0 * sig0);

                float g1 = accum_gate[i][1]; float sig1 = 1.0f / (1.0f + expf(-g1));
                result_vec.y = accum_up[i][1] * (g1 * sig1);

                float g2 = accum_gate[i][2]; float sig2 = 1.0f / (1.0f + expf(-g2));
                result_vec.z = accum_up[i][2] * (g2 * sig2);

                float g3 = accum_gate[i][3]; float sig3 = 1.0f / (1.0f + expf(-g3));
                result_vec.w = accum_up[i][3] * (g3 * sig3);

                *reinterpret_cast<float4*>(&C_row_ptr[current_col]) = result_vec;
            } 
            else {
                for (int j = 0; j < THREAD_N; ++j) {
                    if (current_col + j < N) {
                        float gate_val = accum_gate[i][j];
                        float up_val = accum_up[i][j];
                        float sig_val = 1.0f / (1.0f + expf(-gate_val));
                        C_row_ptr[current_col + j] = up_val * (gate_val * sig_val);
                    }
                }
            }
        }
    }
}


__global__ void fused_short_conv_kernel(
    const float* __restrict__ in_proj,    
    const float* __restrict__ conv_weight,
    const float* __restrict__ conv_bias,
    float* __restrict__ out,  
    int batch,
    int seq_len,
    int hidden,
    int kernel_size)
{
    int tid_c = threadIdx.x; 
    int tid_s = threadIdx.y; 
    
    int c_global = blockIdx.x * 32 + tid_c;
    int b_global = blockIdx.y;
    
    if (c_global >= hidden) return;
    if (tid_s >= seq_len) return;
    
    size_t row_idx = (size_t)b_global * seq_len + tid_s;
    size_t base_offset = row_idx * (3 * hidden);
    
    float val_b = in_proj[base_offset + c_global];
    float val_c = in_proj[base_offset + c_global + hidden];
    float val_g = in_proj[base_offset + c_global + 2 * hidden];
    
    float val_bx = val_b * val_g; 
    
    __shared__ float smem_bx[16][33];
    
    smem_bx[tid_s][tid_c] = val_bx;
    __syncthreads();
    
    float conv_res = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) { 
        if (k < kernel_size) {
            int prev_s = tid_s - (kernel_size - 1) + k;
            if (prev_s >= 0) {
                float x_val = smem_bx[prev_s][tid_c];
                float w_val = conv_weight[c_global * kernel_size + k];
                conv_res += x_val * w_val;
            }
        }
    }
    
    if (conv_bias) {
        conv_res += conv_bias[c_global];
    }
    
    float result = val_c * conv_res;
    
    size_t out_idx = row_idx * hidden + c_global;
    out[out_idx] = result;
}

} // namespace



// ============================================================================
// Tensor Operations - Basic operations on tensors
// ============================================================================

namespace tensor_ops {


constexpr int GEMM_TM = 64;
constexpr int GEMM_TN = 128;
constexpr int GEMM_TK = 16;
constexpr int GEMM_WTM = 8;
constexpr int GEMM_WTN = 4;

constexpr int MOE_TM = 64; 
constexpr int MOE_TN = 128;
constexpr int MOE_TK = 16;
constexpr int MOE_WTM = 8;
constexpr int MOE_WTN = 4;

constexpr int GEMM_BLOCK_M = GEMM_TM / GEMM_WTM;
constexpr int GEMM_BLOCK_N = GEMM_TN / GEMM_WTN;
constexpr int GEMM_NUM_THREADS = GEMM_BLOCK_M * GEMM_BLOCK_N;

static_assert(GEMM_TK % 4 == 0, "TILE_K alignment error");
static_assert((GEMM_TM * GEMM_TK) % (GEMM_NUM_THREADS * 4) == 0, "A-Tile alignment error");
static_assert((GEMM_TN * GEMM_TK) % (GEMM_NUM_THREADS * 4) == 0, "B-Tile alignment error");

constexpr int MOE_BLOCK_M = MOE_TM / MOE_WTM;
constexpr int MOE_BLOCK_N = MOE_TN / MOE_WTN;
constexpr int MOE_NUM_THREADS = MOE_BLOCK_M * MOE_BLOCK_N;

static_assert(MOE_TK % 4 == 0, "TILE_K alignment error");
static_assert((MOE_TM * MOE_TK) % (MOE_NUM_THREADS * 4) == 0, "A-Tile alignment error");
static_assert((MOE_TN * MOE_TK) % (MOE_NUM_THREADS * 4) == 0, "B-Tile alignment error");

void matmul(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream) {
    size_t m = a.size(0);
    size_t k = a.size(1);
    size_t n = b.size(1);

    dim3 blockDim(GEMM_BLOCK_N, GEMM_BLOCK_M);
    dim3 gridDim((n + GEMM_TN - 1) / GEMM_TN, (m + GEMM_TM - 1) / GEMM_TM);
    
    CHECK_CUDA(cudaSetDevice(a.device_id()));
    sgemm_adaptive_unified_opt<GEMM_TM, GEMM_TN, GEMM_TK, GEMM_WTM, GEMM_WTN, false><<<gridDim, blockDim, 0, stream>>>(
        a.data(), b.data(), c.data(), (int)m, (int)n, (int)k);
    CHECK_CUDA(cudaGetLastError());
}

void matmul_transposed(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream) {
    size_t m = a.size(0);
    size_t k = a.size(1);
    size_t n = b.size(0);

    dim3 blockDim(GEMM_BLOCK_N, GEMM_BLOCK_M);
    dim3 gridDim((n + GEMM_TN - 1) / GEMM_TN, (m + GEMM_TM - 1) / GEMM_TM);

    CHECK_CUDA(cudaSetDevice(a.device_id()));
    sgemm_adaptive_unified_opt<GEMM_TM, GEMM_TN, GEMM_TK, GEMM_WTM, GEMM_WTN, true><<<gridDim, blockDim, 0, stream>>>(
        a.data(), b.data(), c.data(), (int)m, (int)n, (int)k);
    CHECK_CUDA(cudaGetLastError());
}

void moe_grouped_matmul_transposed(const float* A_packed,
                                   float** B_ptrs,
                                   float* C_packed,
                                   const int* expert_offsets,
                                   const int* expert_counts,
                                   int topk_total,
                                   int K,
                                   int N,
                                   cudaStream_t stream) {
    if (topk_total <= 0 || K <= 0 || N <= 0) return;

    dim3 blockDim(MOE_BLOCK_N, MOE_BLOCK_M);
    dim3 gridDim((N + MOE_TN - 1) / MOE_TN,
                 (topk_total + MOE_TM - 1) / MOE_TM,
                 NUM_EXPERTS);
    
    sgemm_grouped_adaptive_opt<MOE_TM, MOE_TN, MOE_TK, MOE_WTM, MOE_WTN><<<gridDim, blockDim, 0, stream>>>(
        A_packed, B_ptrs, C_packed, expert_offsets, expert_counts, K, N);
    
    CHECK_CUDA(cudaGetLastError());
}

constexpr int DF_TM = 64; 
constexpr int DF_TN = 128;
constexpr int DF_TK = 16;
constexpr int DF_WTM = 8;
constexpr int DF_WTN = 4;
constexpr int DF_BLOCK_M = DF_TM / DF_WTM;
constexpr int DF_BLOCK_N = DF_TN / DF_WTN;

void moe_grouped_double_fused_gate_up(const float* A_packed,
                               float** B_gate_ptrs,   
                               float** B_up_ptrs,      
                               float* C_packed,       
                               const int* expert_offsets,
                               const int* expert_counts,
                               int topk_total,
                               int K,
                               int N,
                               cudaStream_t stream) {
    if (topk_total <= 0 || K <= 0 || N <= 0) return;
    dim3 blockDim(DF_BLOCK_N, DF_BLOCK_M);
    dim3 gridDim((N + DF_TN - 1) / DF_TN, (topk_total + DF_TM - 1) / DF_TM, NUM_EXPERTS);
    
    sgemm_grouped_double_fused_gate_up<DF_TM, DF_TN, DF_TK, DF_WTM, DF_WTN><<<gridDim, blockDim, 0, stream>>>(
        A_packed, B_gate_ptrs, B_up_ptrs, C_packed, expert_offsets, expert_counts, K, N);
    
    CHECK_CUDA(cudaGetLastError());
}

void mlp_fused_gate_up(const Tensor& x, const Tensor& w1, const Tensor& w3, Tensor& y, cudaStream_t stream) {
    size_t m = x.size(0);
    size_t k = x.size(1);
    size_t n = w1.size(0); 

    dim3 blockDim(DF_BLOCK_N, DF_BLOCK_M);
    dim3 gridDim((n + DF_TN - 1) / DF_TN, (m + DF_TM - 1) / DF_TM);
    
    sgemm_double_fused_gate_up_dense<DF_TM, DF_TN, DF_TK, DF_WTM, DF_WTN><<<gridDim, blockDim, 0, stream>>>(
        x.data(), w1.data(), w3.data(), y.data(), (int)m, (int)n, (int)k);
    CHECK_CUDA(cudaGetLastError());
}

void run_fused_short_conv(const Tensor& in_proj, 
                          const Tensor& conv_weight, 
                          const Tensor* conv_bias, 
                          Tensor& out, 
                          int kernel_size, 
                          cudaStream_t stream) {
    size_t total_rows = in_proj.size(0); 
    size_t hidden3 = in_proj.size(1);
    size_t hidden = hidden3 / 3;
    
    int seq_len = 16; 
    int batch = total_rows / seq_len;
    
    dim3 block(32, seq_len);
    dim3 grid((hidden + 31) / 32, batch);
    
    const float* bias_ptr = (conv_bias && conv_bias->size() > 0) ? conv_bias->data() : nullptr;
    
    fused_short_conv_kernel<<<grid, block, 0, stream>>>(
        in_proj.data(),
        conv_weight.data(),
        bias_ptr,
        out.data(),
        batch,
        seq_len,
        (int)hidden,
        kernel_size
    );
    CHECK_CUDA(cudaGetLastError());
}

// Element-wise operations
void add(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream) {
    size_t n = a.size();
    int blocks = (n + BLOCK - 1) / BLOCK;
    CHECK_CUDA(cudaSetDevice(a.device_id()));
    add_kernel<<<blocks, BLOCK, 0, stream>>>(a.data(), b.data(), c.data(), n);
    CHECK_CUDA(cudaGetLastError());
}

void add_scalar(const Tensor& a, float b, Tensor& c, cudaStream_t stream) {
    size_t n = a.size();
    int blocks = (n + BLOCK - 1) / BLOCK;
    CHECK_CUDA(cudaSetDevice(a.device_id()));
    add_scalar_kernel<<<blocks, BLOCK, 0, stream>>>(a.data(), b, c.data(), n);
    CHECK_CUDA(cudaGetLastError());
}

void mul(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream) {
    size_t n = a.size();
    int blocks = (n + BLOCK - 1) / BLOCK;
    CHECK_CUDA(cudaSetDevice(a.device_id()));
    mul_kernel<<<blocks, BLOCK, 0, stream>>>(a.data(), b.data(), c.data(), n);
    CHECK_CUDA(cudaGetLastError());
}

void mul_scalar(const Tensor& a, float b, Tensor& c, cudaStream_t stream) {
    size_t n = a.size();
    int blocks = (n + BLOCK - 1) / BLOCK;
    CHECK_CUDA(cudaSetDevice(a.device_id()));
    mul_scalar_kernel<<<blocks, BLOCK, 0, stream>>>(a.data(), b, c.data(), n);
    CHECK_CUDA(cudaGetLastError());
}

// Activation functions
void sigmoid(const Tensor& x, Tensor& y, cudaStream_t stream) {
    size_t n = x.size();
    int blocks = (n + BLOCK - 1) / BLOCK;
    CHECK_CUDA(cudaSetDevice(x.device_id()));
    sigmoid_kernel<<<blocks, BLOCK, 0, stream>>>(x.data(), y.data(), n);
    CHECK_CUDA(cudaGetLastError());
}

void silu(const Tensor& x, Tensor& y, cudaStream_t stream) {
    size_t n = x.size();
    int blocks = (n + BLOCK - 1) / BLOCK;
    CHECK_CUDA(cudaSetDevice(x.device_id()));
    silu_kernel<<<blocks, BLOCK, 0, stream>>>(x.data(), y.data(), n);
    CHECK_CUDA(cudaGetLastError());
}

void softmax(const Tensor& x, Tensor& y, int dim, cudaStream_t stream) {
    (void)dim;
    // For simplicity, assume dim=-1 (last dimension)
    size_t outer_size = 1;
    for (size_t i = 0; i < x.ndim() - 1; i++) {
        outer_size *= x.size(i);
    }
    size_t inner_size = x.size(-1);
    
    dim3 blocks(outer_size);
    dim3 threads(std::min<size_t>(inner_size, 256));
    size_t shmem = threads.x * 2 * sizeof(float);
    CHECK_CUDA(cudaSetDevice(x.device_id()));
    softmax_kernel<<<blocks, threads, shmem, stream>>>(x.data(), y.data(), inner_size);
    CHECK_CUDA(cudaGetLastError());
}

// Normalization
void rms_norm(const Tensor& x, const Tensor& weight, float eps, Tensor& y, cudaStream_t stream) {
    size_t outer_size = 1;
    for (size_t i = 0; i < x.ndim() - 1; i++) {
        outer_size *= x.size(i);
    }
    size_t hidden_size = x.size(-1);
    dim3 blocks(outer_size);
    dim3 threads(std::min<size_t>(hidden_size, 256));
    size_t shmem = threads.x * sizeof(float);
    CHECK_CUDA(cudaSetDevice(x.device_id()));
    rms_norm_kernel<<<blocks, threads, shmem, stream>>>(x.data(), weight.data(), y.data(),
                                               hidden_size, eps, outer_size);
    CHECK_CUDA(cudaGetLastError());
}

// RoPE operations
void compute_rope_embeddings(size_t head_dim, size_t max_seq_len, float theta,
                             Tensor& cos, Tensor& sin, cudaStream_t stream) {
    std::vector<float> inv_freq_host(head_dim / 2);
    for (size_t i = 0; i < head_dim / 2; i++) {
        inv_freq_host[i] = 1.0f / std::pow(theta, (float)(2 * i) / head_dim);
    }
    float* inv_freq_dev = nullptr;
    CHECK_CUDA(cudaSetDevice(cos.device_id()));
    CHECK_CUDA(cudaMalloc(&inv_freq_dev, inv_freq_host.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpyAsync(inv_freq_dev, inv_freq_host.data(),
                               inv_freq_host.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    size_t half_dim = head_dim / 2;
    int threads = static_cast<int>(std::min<size_t>(256, half_dim));
    size_t total = half_dim * max_seq_len;
    dim3 grid((total + threads - 1) / threads);
    rope_table_kernel<<<grid, threads, 0, stream>>>(head_dim, max_seq_len, theta,
                                         cos.data(), sin.data(), inv_freq_dev);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaFree(inv_freq_dev));
    CHECK_CUDA(cudaStreamSynchronize(stream));
}

void apply_rotary_pos_emb(Tensor& q, Tensor& k, const Tensor& cos, const Tensor& sin, cudaStream_t stream) {
    // q: (batch, num_q_heads, seq_len, head_dim)
    // k: (batch, num_kv_heads, seq_len, head_dim)
    // cos, sin: (seq_len, head_dim)
    // 
    // Apply rotation: q_embed = (q * cos) + (rotate_half(q) * sin)
    // rotate_half: concat([-x2, x1]) where x1=x[..., :head_dim/2], x2=x[..., head_dim/2:]
    
    size_t batch = q.size(0);
    size_t num_q_heads = q.size(1);
    size_t num_kv_heads = k.size(1);
    size_t seq_len = q.size(2);
    size_t head_dim = q.size(3);
    size_t half_dim = head_dim / 2;
    int threads = static_cast<int>(std::min<size_t>(256, half_dim));
    dim3 grid_q(seq_len, num_q_heads, batch);
    dim3 grid_k(seq_len, num_kv_heads, batch);
    CHECK_CUDA(cudaSetDevice(q.device_id()));
    rope_kernel<<<grid_q, threads, 0, stream>>>(q.data(), cos.data(), sin.data(),
                                     batch, num_q_heads, seq_len, head_dim);
    rope_kernel<<<grid_k, threads, 0, stream>>>(k.data(), cos.data(), sin.data(),
                                     batch, num_kv_heads, seq_len, head_dim);
    CHECK_CUDA(cudaGetLastError());
}

// Grouped Query Attention operations
void repeat_kv(const Tensor& x, size_t n_rep, Tensor& y, cudaStream_t stream) {
    if (n_rep == 1) {
        CHECK_CUDA(cudaSetDevice(x.device_id()));
        CHECK_CUDA(cudaMemcpyAsync(y.data(), x.data(), x.size() * sizeof(float),
                              cudaMemcpyDeviceToDevice, stream));
        return;
    }
    
    // x: (batch, num_kv_heads, seq_len, head_dim)
    // y: (batch, num_kv_heads * n_rep, seq_len, head_dim)
    size_t batch = x.size(0);
    size_t num_kv_heads = x.size(1);
    size_t seq_len = x.size(2);
    size_t head_dim = x.size(3);
    int threads_y = static_cast<int>(n_rep);
    int threads_x = static_cast<int>(std::min<size_t>(128, head_dim));
    if (threads_x * threads_y > 1024) {
        threads_x = 1024 / threads_y;
        threads_x = std::max(threads_x, 1);
    }
    dim3 threads(threads_x, threads_y);
    dim3 grid(seq_len, num_kv_heads, batch);
    CHECK_CUDA(cudaSetDevice(x.device_id()));
    repeat_kv_kernel<<<grid, threads, 0, stream>>>(x.data(), y.data(), batch, num_kv_heads,
                                        n_rep, seq_len, head_dim);
    CHECK_CUDA(cudaGetLastError());
}

// Convolution operations
void causal_conv1d(const Tensor& x, const Tensor& weight, const Tensor* bias, Tensor& y, cudaStream_t stream) {
    // x: (batch, channels, seq_len) - Conv1d format
    // weight: (channels, 1, kernel_size) - grouped conv weights
    // bias: (channels) [optional]
    // y: (batch, channels, seq_len)
    
    size_t batch = x.size(0);
    size_t channels = x.size(1);
    size_t seq_len = x.size(2);
    size_t kernel_size = weight.size(2);
    
    int threads = 256;
    dim3 blocks((seq_len + threads - 1) / threads, channels, batch);
    const float* bias_ptr = (bias && bias->size() > 0) ? bias->data() : nullptr;
    CHECK_CUDA(cudaSetDevice(x.device_id()));
    conv1d_kernel<<<blocks, threads, 0, stream>>>(x.data(), weight.data(), bias_ptr, y.data(),
                                       batch, channels, seq_len, kernel_size);
    CHECK_CUDA(cudaGetLastError());
}

void transpose_bsh_to_bhs(const Tensor& src, Tensor& dst, cudaStream_t stream) {
    size_t b = src.size(0);
    size_t s = src.size(1);
    size_t h = src.size(2);
    dim3 threads(BLOCK);
    dim3 blocks((h + threads.x - 1) / threads.x, s, b);
    CHECK_CUDA(cudaSetDevice(src.device_id()));
    transpose3d_kernel<<<blocks, threads, 0, stream>>>(src.data(), dst.data(), b, s, h);
    CHECK_CUDA(cudaGetLastError());
}

void transpose_bshd_to_bhsd(const Tensor& src, Tensor& dst, cudaStream_t stream) {
    size_t b = src.size(0);
    size_t s = src.size(1);
    size_t h = src.size(2);
    size_t d = src.size(3);
    int threads = static_cast<int>(std::min<size_t>(BLOCK, d));
    dim3 blocks((s), h, b);
    CHECK_CUDA(cudaSetDevice(src.device_id()));
    transpose4d_12_kernel<<<blocks, threads, 0, stream>>>(src.data(), dst.data(), b, s, h, d);
    CHECK_CUDA(cudaGetLastError());
}

} // namespace tensor_ops

// ============================================================================
// Layer Implementations - Small building blocks
// ============================================================================

// RMSNorm implementation
RMSNorm::RMSNorm(const std::string& weight_file, int device_id) : device_id_(device_id) {
    weight_ = Tensor::load_from_file(weight_file, device_id_);
}

void RMSNorm::forward(const Tensor& x, Tensor& y, cudaStream_t stream) {
    CHECK_CUDA(cudaSetDevice(device_id_));
    tensor_ops::rms_norm(x, weight_, RMS_NORM_EPS, y, stream);
}

// RotaryEmbedding implementation
RotaryEmbedding::RotaryEmbedding(int device_id) : device_id_(device_id), max_seq_len_(MAX_POSITION_EMBEDDINGS) {
    cos_cached_ = Tensor({max_seq_len_, HEAD_DIM}, device_id_);
    sin_cached_ = Tensor({max_seq_len_, HEAD_DIM}, device_id_);
    tensor_ops::compute_rope_embeddings(HEAD_DIM, max_seq_len_, ROPE_THETA, 
                                       cos_cached_, sin_cached_, 0);
}

void RotaryEmbedding::forward(size_t seq_len, Tensor& cos, Tensor& sin, cudaStream_t stream) {
    CHECK_CUDA(cudaSetDevice(device_id_));
    size_t bytes = seq_len * HEAD_DIM * sizeof(float);
    CHECK_CUDA(cudaMemcpyAsync(cos.data(), cos_cached_.data(), bytes, cudaMemcpyDeviceToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(sin.data(), sin_cached_.data(), bytes, cudaMemcpyDeviceToDevice, stream));
}
