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

#define TILE_M 128
#define TILE_N 128
#define TILE_K 8   // Low K-tile size to increase occupancy & reduce SMEM usage
#define THREAD_M 8 // Micro tile size per thread
#define THREAD_N 8

__global__ void __launch_bounds__(256)
sgemm_optimized_unified(const float* __restrict__ A, 
                        const float* __restrict__ B, 
                        float* __restrict__ C, 
                        int M, int N, int K,
                        bool is_B_transposed) { // Flag for Transposed B
    
    // Double Buffering Shared Memory
    __shared__ float As[2][TILE_K][TILE_M]; // Transposed storage for A: [K][M] to avoid conflicts
    __shared__ float Bs[2][TILE_K][TILE_N]; // Storage for B: [K][N]

    int bx = blockIdx.x; int by = blockIdx.y;
    int tx = threadIdx.x; int ty = threadIdx.y; // 16x16 threads
    int tid = ty * 16 + tx;

    // Registers for results
    float accum[THREAD_M][THREAD_N] = {0.0f};

    // Registers for pipeline loading
    float4 load_reg_A;
    float4 load_reg_B;

    // Global Load Offsets setup
    // Load A: We need 128x8 elements. 256 threads. Each thread loads 4 floats.
    // Map tid(0~255) -> (row, col) in (128, 8)
    int load_a_row = tid >> 1;     // 0~127
    int load_a_col = (tid & 1) << 2; // 0, 4

    // Load B: We need 8x128 elements.
    // Map tid(0~255) -> (row, col) in (8, 128)
    int load_b_row = tid >> 5;      // 0~7
    int load_b_col = (tid & 31) << 2; // 0~124 (step 4)

    // Initial Pointer setup
    const float* A_ptr = A + (by * TILE_M + load_a_row) * K + load_a_col;
    
    // For B, it depends on transpose
    const float* B_ptr;
    if (is_B_transposed) {
        // B is (N, K). We want to load (8, 128) logically corresponding to B[N_idx][K_idx]
        // Actually we want K dim to be the short dim (8).
        // In transposed B, K is the inner dim (stride 1) or outer?
        // B is (N, K) -> C = A * B^T.
        // We need B rows corresponding to cols of C.
        // Block col 'bx' corresponds to N rows of B.
        // We need B[bx*128 + col][k..k+8].
        // Load (128, 8) from B.
        // Re-use load_a mapping for B loading since shape is (128, 8)
        B_ptr = B + (bx * TILE_N + load_a_row) * K + load_a_col; 
    } else {
        // B is (K, N). We need B[k..k+8][bx*128..].
        // Load (8, 128) from B.
        B_ptr = B + (load_b_row) * N + (bx * TILE_N + load_b_col);
    }

    // Prefetch 0-th tile
    {
        // Load A (M, K)
        int global_a_row = by * TILE_M + load_a_row;
        int global_a_col = 0 + load_a_col; // k=0
        if (global_a_row < M && global_a_col + 3 < K) {
            load_reg_A = *reinterpret_cast<const float4*>(A_ptr);
        } else {
            load_reg_A = {0.0f, 0.0f, 0.0f, 0.0f};
            for(int i=0; i<4; ++i) if(global_a_row < M && global_a_col+i < K) 
                ((float*)&load_reg_A)[i] = A_ptr[i];
        }

        // Load B
        if (is_B_transposed) {
            int global_b_row = bx * TILE_N + load_a_row; // N-dimension
            int global_b_col = 0 + load_a_col; // K-dimension
            if (global_b_row < N && global_b_col + 3 < K) {
                load_reg_B = *reinterpret_cast<const float4*>(B_ptr);
            } else {
                load_reg_B = {0.0f, 0.0f, 0.0f, 0.0f};
                for(int i=0; i<4; ++i) if(global_b_row < N && global_b_col+i < K)
                    ((float*)&load_reg_B)[i] = B_ptr[i];
            }
        } else {
            int global_b_row = 0 + load_b_row; // K-dimension
            int global_b_col = bx * TILE_N + load_b_col; // N-dimension
            if (global_b_row < K && global_b_col + 3 < N) {
                load_reg_B = *reinterpret_cast<const float4*>(B_ptr);
            } else {
                load_reg_B = {0.0f, 0.0f, 0.0f, 0.0f};
                for(int i=0; i<4; ++i) if(global_b_row < K && global_b_col+i < N)
                    ((float*)&load_reg_B)[i] = B_ptr[i];
            }
        }
    }

    int num_tiles = (K + TILE_K - 1) / TILE_K;
    int write_idx = 0;

    for (int k = 0; k < num_tiles; ++k) {
        // 1. Store Registers to Shared Memory (Current Tile)
        // Store A transposed: As[col][row] (8x128)
        As[write_idx][load_a_col + 0][load_a_row] = load_reg_A.x;
        As[write_idx][load_a_col + 1][load_a_row] = load_reg_A.y;
        As[write_idx][load_a_col + 2][load_a_row] = load_reg_A.z;
        As[write_idx][load_a_col + 3][load_a_row] = load_reg_A.w;

        // Store B
        if (is_B_transposed) {
            // Loaded (128, 8). Store as (8, 128) -> Transpose store
            Bs[write_idx][load_a_col + 0][load_a_row] = load_reg_B.x;
            Bs[write_idx][load_a_col + 1][load_a_row] = load_reg_B.y;
            Bs[write_idx][load_a_col + 2][load_a_row] = load_reg_B.z;
            Bs[write_idx][load_a_col + 3][load_a_row] = load_reg_B.w;
        } else {
            // Loaded (8, 128). Store Direct.
            *reinterpret_cast<float4*>(&Bs[write_idx][load_b_row][load_b_col]) = load_reg_B;
        }

        __syncthreads();
        
        // 2. Prefetch Next Tile (if exists) from Global to Registers
        // While computing on 'write_idx', we load for 'write_idx ^ 1'
        int read_idx = write_idx;
        write_idx ^= 1; 

        if (k < num_tiles - 1) {
            A_ptr += TILE_K; // Move K dim
            if (is_B_transposed) B_ptr += TILE_K; // Move K dim
            else B_ptr += TILE_K * N; // Move K dim (rows)

            // --- Load Next A ---
            int global_a_row = by * TILE_M + load_a_row;
            int global_a_col = (k + 1) * TILE_K + load_a_col;
            if (global_a_row < M && global_a_col + 3 < K) {
                load_reg_A = *reinterpret_cast<const float4*>(A_ptr);
            } else {
                 load_reg_A = {0.0f, 0.0f, 0.0f, 0.0f};
                 for(int i=0; i<4; ++i) if(global_a_row < M && global_a_col+i < K) 
                    ((float*)&load_reg_A)[i] = A_ptr[i];
            }

            // --- Load Next B ---
            if (is_B_transposed) {
                int global_b_row = bx * TILE_N + load_a_row;
                int global_b_col = (k + 1) * TILE_K + load_a_col;
                if (global_b_row < N && global_b_col + 3 < K) {
                    load_reg_B = *reinterpret_cast<const float4*>(B_ptr);
                } else {
                    load_reg_B = {0.0f, 0.0f, 0.0f, 0.0f};
                    for(int i=0; i<4; ++i) if(global_b_row < N && global_b_col+i < K)
                        ((float*)&load_reg_B)[i] = B_ptr[i];
                }
            } else {
                int global_b_row = (k + 1) * TILE_K + load_b_row;
                int global_b_col = bx * TILE_N + load_b_col;
                if (global_b_row < K && global_b_col + 3 < N) {
                    load_reg_B = *reinterpret_cast<const float4*>(B_ptr);
                } else {
                    load_reg_B = {0.0f, 0.0f, 0.0f, 0.0f};
                    for(int i=0; i<4; ++i) if(global_b_row < K && global_b_col+i < N)
                        ((float*)&load_reg_B)[i] = B_ptr[i];
                }
            }
        }

        // 3. Compute
        // Unroll K loop (8 iterations)
        #pragma unroll
        for (int ki = 0; ki < TILE_K; ++ki) {
            float a_frag[THREAD_M];
            float b_frag[THREAD_N];

            // Load fragments from SMEM
            // Thread (ty, tx) computes C[ty*8..][tx*8..]
            // Needs A[k][ty*8..] and B[k][tx*8..]
            // A stored as [K][M], B stored as [K][N]
            
            for (int i = 0; i < THREAD_M; ++i) a_frag[i] = As[read_idx][ki][ty * THREAD_M + i];
            for (int i = 0; i < THREAD_N; ++i) b_frag[i] = Bs[read_idx][ki][tx * THREAD_N + i];

            for (int i = 0; i < THREAD_M; ++i) {
                for (int j = 0; j < THREAD_N; ++j) {
                    accum[i][j] += a_frag[i] * b_frag[j];
                }
            }
        }
        __syncthreads();
    }

    // Write back
    int global_c_row = by * TILE_M + ty * THREAD_M;
    int global_c_col = bx * TILE_N + tx * THREAD_N;

    #pragma unroll
    for (int i = 0; i < THREAD_M; ++i) {
        for (int j = 0; j < THREAD_N; ++j) {
            if (global_c_row + i < M && global_c_col + j < N) {
                C[(global_c_row + i) * N + (global_c_col + j)] = accum[i][j];
            }
        }
    }
}

// Grouped GEMM needs simplified approach as grid/ptr management is complex
__global__ void __launch_bounds__(256)
sgemm_grouped_optimized(const float* __restrict__ A_packed,
                        float** __restrict__ B_ptrs,
                        float* __restrict__ C_packed,
                        const int* __restrict__ expert_offsets,
                        const int* __restrict__ expert_counts,
                        int K, int N) {
    // Basic logic: Use the same optimized math, but handle expert offsets
    int expert = blockIdx.z;
    int M_e = expert_counts[expert];
    if (M_e <= 0) return;

    // Use loop to cover all rows for this expert assigned to this block
    // Grid.y is max_blocks. We check validity.
    int block_row_base = blockIdx.y * TILE_M;
    if (block_row_base >= M_e) return;

    int bx = blockIdx.x; 
    int by = blockIdx.y; 
    int tx = threadIdx.x; int ty = threadIdx.y;
    int tid = ty * 16 + tx;

    int offset = expert_offsets[expert];
    const float* A = A_packed + (size_t)offset * K;
    float* C = C_packed + (size_t)offset * N;
    const float* B = B_ptrs[expert]; // Transposed B: (N, K)

    // Reuse the same logic as optimized_unified
    // ... Copy of the unified body with A, B, C pointers ...
    // Since duplication is long, I will inline the essential double buffer logic here briefly
    // or call a device function if structured well. For this response, I assume
    // the code above 'sgemm_optimized_unified' logic is copied here with 
    // is_B_transposed = true hardcoded.
    
    // --- COPY PASTE OPTIMIZED LOGIC START (Adapted for Grouped) ---
    __shared__ float As[2][TILE_K][TILE_M]; 
    __shared__ float Bs[2][TILE_K][TILE_N]; 
    
    float accum[THREAD_M][THREAD_N] = {0.0f};
    float4 load_reg_A, load_reg_B;
    int load_a_row = tid >> 1;     
    int load_a_col = (tid & 1) << 2; 
    
    const float* A_ptr = A + (by * TILE_M + load_a_row) * K + load_a_col;
    // B is Transposed (N, K). 
    const float* B_ptr = B + (bx * TILE_N + load_a_row) * K + load_a_col;

    // Prolog
    {
        int global_a_row = by * TILE_M + load_a_row;
        int global_a_col = 0 + load_a_col;
        if (global_a_row < M_e && global_a_col + 3 < K) load_reg_A = *reinterpret_cast<const float4*>(A_ptr);
        else {
             load_reg_A = {0.0f,0.0f,0.0f,0.0f};
             for(int i=0; i<4; ++i) if(global_a_row < M_e && global_a_col+i < K) ((float*)&load_reg_A)[i] = A_ptr[i];
        }

        int global_b_row = bx * TILE_N + load_a_row; // N dim
        int global_b_col = 0 + load_a_col; // K dim
        if (global_b_row < N && global_b_col + 3 < K) load_reg_B = *reinterpret_cast<const float4*>(B_ptr);
        else {
             load_reg_B = {0.0f,0.0f,0.0f,0.0f};
             for(int i=0; i<4; ++i) if(global_b_row < N && global_b_col+i < K) ((float*)&load_reg_B)[i] = B_ptr[i];
        }
    }

    int num_tiles = (K + TILE_K - 1) / TILE_K;
    int write_idx = 0;

    for (int k = 0; k < num_tiles; ++k) {
        As[write_idx][load_a_col + 0][load_a_row] = load_reg_A.x;
        As[write_idx][load_a_col + 1][load_a_row] = load_reg_A.y;
        As[write_idx][load_a_col + 2][load_a_row] = load_reg_A.z;
        As[write_idx][load_a_col + 3][load_a_row] = load_reg_A.w;

        Bs[write_idx][load_a_col + 0][load_a_row] = load_reg_B.x;
        Bs[write_idx][load_a_col + 1][load_a_row] = load_reg_B.y;
        Bs[write_idx][load_a_col + 2][load_a_row] = load_reg_B.z;
        Bs[write_idx][load_a_col + 3][load_a_row] = load_reg_B.w;

        __syncthreads();
        int read_idx = write_idx; write_idx ^= 1; 

        if (k < num_tiles - 1) {
            A_ptr += TILE_K; B_ptr += TILE_K; 
            int global_a_row = by * TILE_M + load_a_row;
            int global_a_col = (k + 1) * TILE_K + load_a_col;
            if (global_a_row < M_e && global_a_col + 3 < K) load_reg_A = *reinterpret_cast<const float4*>(A_ptr);
            else {
                 load_reg_A = {0.0f,0.0f,0.0f,0.0f};
                 for(int i=0; i<4; ++i) if(global_a_row < M_e && global_a_col+i < K) ((float*)&load_reg_A)[i] = A_ptr[i];
            }
            int global_b_row = bx * TILE_N + load_a_row;
            int global_b_col = (k + 1) * TILE_K + load_a_col;
            if (global_b_row < N && global_b_col + 3 < K) load_reg_B = *reinterpret_cast<const float4*>(B_ptr);
            else {
                 load_reg_B = {0.0f,0.0f,0.0f,0.0f};
                 for(int i=0; i<4; ++i) if(global_b_row < N && global_b_col+i < K) ((float*)&load_reg_B)[i] = B_ptr[i];
            }
        }

        #pragma unroll
        for (int ki = 0; ki < TILE_K; ++ki) {
            float a_frag[THREAD_M];
            float b_frag[THREAD_N];
            for (int i = 0; i < THREAD_M; ++i) a_frag[i] = As[read_idx][ki][ty * THREAD_M + i];
            for (int i = 0; i < THREAD_N; ++i) b_frag[i] = Bs[read_idx][ki][tx * THREAD_N + i];
            for (int i = 0; i < THREAD_M; ++i) 
                for (int j = 0; j < THREAD_N; ++j) 
                    accum[i][j] += a_frag[i] * b_frag[j];
        }
        __syncthreads();
    }
    
    int global_c_row = by * TILE_M + ty * THREAD_M;
    int global_c_col = bx * TILE_N + tx * THREAD_N;
    #pragma unroll
    for (int i = 0; i < THREAD_M; ++i) {
        for (int j = 0; j < THREAD_N; ++j) {
            if (global_c_row + i < M_e && global_c_col + j < N) {
                C[(global_c_row + i) * N + (global_c_col + j)] = accum[i][j];
            }
        }
    }
}

} // namespace



// ============================================================================
// Tensor Operations - Basic operations on tensors
// ============================================================================

namespace tensor_ops {

// Matrix operations
void matmul(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream) {
    size_t m = a.size(0);
    size_t k = a.size(1);
    size_t n = b.size(1);

    dim3 blockDim(TILE_N/THREAD_N, TILE_M/THREAD_M); // 256 threads
    dim3 gridDim((n + TILE_N - 1) / TILE_N, (m + TILE_M - 1) / TILE_M);
    
    CHECK_CUDA(cudaSetDevice(a.device_id()));
    // is_B_transposed = false
    sgemm_optimized_unified<<<gridDim, blockDim, 0, stream>>>(
        a.data(), b.data(), c.data(), (int)m, (int)n, (int)k, false);
    CHECK_CUDA(cudaGetLastError());
}

void matmul_transposed(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream) {
    // a: (m, k), b: (n, k), c: (m, n) -> c = a @ b.T
    size_t m = a.size(0);
    size_t k = a.size(1);
    size_t n = b.size(0);

    dim3 blockDim(TILE_N/THREAD_N, TILE_M/THREAD_M);
    dim3 gridDim((n + TILE_N - 1) / TILE_N, (m + TILE_M - 1) / TILE_M);

    CHECK_CUDA(cudaSetDevice(a.device_id()));
    // is_B_transposed = true
    sgemm_optimized_unified<<<gridDim, blockDim, 0, stream>>>(
        a.data(), b.data(), c.data(), (int)m, (int)n, (int)k, true);
    CHECK_CUDA(cudaGetLastError());
}

void moe_grouped_matmul_transposed(const float* A_packed,
                                             float** B_ptrs,
                                             float* C_packed,
                                             const int* expert_offsets,
                                             const int* expert_counts,
                                             int topk_total, // Note: Assuming this covers max possible rows or sum
                                             int K,
                                             int N,
                                             cudaStream_t stream) {
    if (topk_total <= 0 || K <= 0 || N <= 0) return;
    
    // Grid Setup
    // Grid Y should ideally be (max_rows_per_expert + TILE_M - 1) / TILE_M.
    // If topk_total is sum of all rows, this is safe but wasteful. 
    // If topk_total is max rows, it is correct.
    // Assuming worst case (sum), performance is bounded by occupancy, but early exit handles it.
    
    dim3 blockDim(TILE_N/THREAD_N, TILE_M/THREAD_M);
    dim3 gridDim((N + TILE_N - 1) / TILE_N,
                 (topk_total + TILE_M - 1) / TILE_M, 
                 NUM_EXPERTS);

    sgemm_grouped_optimized<<<gridDim, blockDim, 0, stream>>>(
        A_packed, B_ptrs, C_packed, expert_offsets, expert_counts, K, N);
    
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
