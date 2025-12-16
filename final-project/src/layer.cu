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

constexpr int TILE_SIZE = 64;
constexpr int MICRO_TILE_M = 8;
constexpr int MICRO_TILE_N = 4;
constexpr int THREADS_PER_BLOCK_Y = (TILE_SIZE / MICRO_TILE_M);
constexpr int THREADS_PER_BLOCK_X = (TILE_SIZE / MICRO_TILE_N);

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

__global__ void sgemm_kernel(const float* A, const float* B, float* C, int M,
                              int N, int K) {
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    const int blockRow = blockIdx.y;
    const int blockCol = blockIdx.x;

    const int threadTileRow = threadIdx.y * MICRO_TILE_M;  
    const int threadTileCol = threadIdx.x * MICRO_TILE_N;

    const int globalRowBase = blockRow * TILE_SIZE + threadTileRow;
    const int globalColBase = blockCol * TILE_SIZE + threadTileCol;

    float accum[MICRO_TILE_M][MICRO_TILE_N];

#pragma unroll
    for (int i = 0; i < MICRO_TILE_M; ++i)
#pragma unroll
        for (int j = 0; j < MICRO_TILE_N; ++j)
            accum[i][j] = 0.0f;

    const int numKTiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (int tileK = 0; tileK < numKTiles; ++tileK) {

        const int kBase = tileK * TILE_SIZE;

        for (int mi = 0; mi < MICRO_TILE_M; ++mi) {
            const int globalRow = globalRowBase + mi;
            const int tileRow   = threadTileRow + mi;

            for (int vecCol = threadIdx.x * 4; vecCol < TILE_SIZE; vecCol += 4 * THREADS_PER_BLOCK_X) {
                const int globalCol = kBase + vecCol;

                if (globalRow < M && globalCol + 3 < K) {
                    const float4* src = reinterpret_cast<const float4*>(
                        &A[globalRow * K + globalCol]);
                    float4* dst = reinterpret_cast<float4*>(
                        &As[tileRow][vecCol]);
                    *dst = *src;
                } else {
#pragma unroll
                    for (int lane = 0; lane < 4; ++lane) {
                        int gCol = globalCol + lane;
                        int tCol = vecCol + lane;
                        As[tileRow][tCol] =
                            (globalRow < M && gCol < K) 
                                ? A[globalRow * K + gCol]
                                : 0.0f;
                    }
                }
            }
        }

        for (int mi = 0; mi < MICRO_TILE_M; ++mi) {
            int tileRow = threadTileRow + mi;
            int globalRow = kBase + tileRow;

            for (int vecCol = threadIdx.x * 4; vecCol < TILE_SIZE; vecCol += 4 * THREADS_PER_BLOCK_X) {
                const int globalCol = blockCol * TILE_SIZE + vecCol;

                if (globalRow < K && globalCol + 3 < N) {
                    const float4* src = reinterpret_cast<const float4*>(
                        &B[globalRow * N + globalCol]);
                    float4* dst = reinterpret_cast<float4*>(
                        &Bs[tileRow][vecCol]);
                    *dst = *src;
                } else {
#pragma unroll
                    for (int lane = 0; lane < 4; ++lane) {
                        int gCol = globalCol + lane;
                        int tCol = vecCol + lane;
                        Bs[tileRow][tCol] =
                            (globalRow < K && gCol < N)
                                ? B[globalRow * N + gCol]
                                : 0.0f;
                    }
                }
            }
        }

        __syncthreads();

#pragma unroll
        for (int kInner = 0; kInner < TILE_SIZE; ++kInner) {

            float bFragment[MICRO_TILE_N];
#pragma unroll
            for (int nj = 0; nj < MICRO_TILE_N; ++nj) {
                bFragment[nj] = Bs[kInner][threadTileCol + nj];
            }

#pragma unroll
            for (int mi = 0; mi < MICRO_TILE_M; ++mi) {
                float aVal = As[threadTileRow + mi][kInner];
#pragma unroll
                for (int nj = 0; nj < MICRO_TILE_N; ++nj) {
                    accum[mi][nj] += aVal * bFragment[nj];
                }
            }
        }

        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < MICRO_TILE_M; ++mi) {
        int gRow = globalRowBase + mi;
        if (gRow >= M) continue;

#pragma unroll
        for (int nj = 0; nj < MICRO_TILE_N; ++nj) {
            int gCol = globalColBase + nj;
            if (gCol < N) {
                C[gRow * N + gCol] = accum[mi][nj];
            }
        }
    }
}

__global__ void sgemm_BT_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
  __shared__ float A_Tile[TILE_SIZE][TILE_SIZE];
  __shared__ float B_Tile[TILE_SIZE][TILE_SIZE]; 

  const int block_global_row_base = blockIdx.y * TILE_SIZE; 
  const int block_global_col_base = blockIdx.x * TILE_SIZE;
  
  const int thread_tile_row_base = threadIdx.y * MICRO_TILE_M;
  const int thread_tile_col_base = threadIdx.x * MICRO_TILE_N;
  
  const int thread_global_row_base = block_global_row_base + thread_tile_row_base;
  const int thread_global_col_base = block_global_col_base + thread_tile_col_base;

  float accum[MICRO_TILE_M][MICRO_TILE_N];

#pragma unroll
  for (int mtile_row = 0; mtile_row < MICRO_TILE_M; ++mtile_row) {
#pragma unroll
    for (int mtile_col = 0; mtile_col < MICRO_TILE_N; ++mtile_col) {
      accum[mtile_row][mtile_col] = 0.0f;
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

        if (global_row < M && global_vec_col + 3 < K) {
          const float4* srcA = reinterpret_cast<const float4*>(&A[global_row * K + global_vec_col]);
          float4* dstA = reinterpret_cast<float4*>(&A_Tile[tile_row][tile_vec_col]);
          *dstA = *srcA;
        } else {
#pragma unroll
          for (int lane = 0; lane < 4; ++lane) {
            int global_col = global_vec_col + lane;
            int tile_col = tile_vec_col + lane;
            A_Tile[tile_row][tile_col] = (global_row < M && global_col < K)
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

        int global_n_idx = block_global_col_base + tile_n_idx; // Global N index
        int global_k_idx = k_tile_base + tile_k_idx;           // Global K index

        float4 val = {0.0f, 0.0f, 0.0f, 0.0f};

        if (global_n_idx < N && global_k_idx + 3 < K) {
           val = *reinterpret_cast<const float4*>(&B[global_n_idx * K + global_k_idx]);
        } else {
#pragma unroll
           for(int i=0; i<4; ++i) {
               int cur_k = global_k_idx + i;
               if(global_n_idx < N && cur_k < K) {
                   // float4 흉내내서 수동 로딩
                   ((float*)&val)[i] = B[global_n_idx * K + cur_k];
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
        // B_Tile[k][col] 접근. 전치해뒀으므로 Bank Conflict 없음.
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
    if (globalRow >= M) continue;
#pragma unroll
    for (int ni = 0; ni < MICRO_TILE_N; ++ni) {
      int globalCol = thread_global_col_base + ni;
      if (globalCol < N) {
        C[globalRow * N + globalCol] = accum[mi][ni];
      }
    }
  }
}


constexpr int MOE_TILE_M = 64;   // row (M_e) 방향 작게
constexpr int MOE_TILE_N = 64;   // col (N) 방향 크게 유지
constexpr int MOE_TILE_K = 64;

// Register micro-tile
constexpr int MOE_MICRO_TILE_M = 8;
constexpr int MOE_MICRO_TILE_N = 4;

// Threads per block
constexpr int MOE_TPB_Y = (MOE_TILE_M / MOE_MICRO_TILE_M); // 4
constexpr int MOE_TPB_X = (MOE_TILE_N / MOE_MICRO_TILE_N); // 16

__global__ void moe_sgemm_BT_grouped_kernel(
    const float* __restrict__ A_packed,
    float** __restrict__ B_ptrs,
    float* __restrict__ C_packed,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ expert_counts,
    int K, int N)
{
    __shared__ float A_Tile[MOE_TILE_M][MOE_TILE_K];
    __shared__ float B_Tile[MOE_TILE_K][MOE_TILE_N];

    int expert = blockIdx.z;
    if (expert >= NUM_EXPERTS) return;

    int M_e = expert_counts[expert];
    if (M_e <= 0) return;

    const int block_global_row_base = blockIdx.y * MOE_TILE_M;
    if (block_global_row_base >= M_e) return;

    const int block_global_col_base = blockIdx.x * MOE_TILE_N;

    const int thread_tile_row_base = threadIdx.y * MOE_MICRO_TILE_M;
    const int thread_tile_col_base = threadIdx.x * MOE_MICRO_TILE_N;

    const int thread_global_row_base = block_global_row_base + thread_tile_row_base;
    const int thread_global_col_base = block_global_col_base + thread_tile_col_base;

    int base = expert_offsets[expert];
    const float* A = A_packed + static_cast<size_t>(base) * K;
    float* C = C_packed + static_cast<size_t>(base) * N;
    const float* B = B_ptrs[expert];

    float accum[MOE_MICRO_TILE_M][MOE_MICRO_TILE_N];
#pragma unroll
    for (int mi = 0; mi < MOE_MICRO_TILE_M; ++mi)
#pragma unroll
        for (int ni = 0; ni < MOE_MICRO_TILE_N; ++ni)
            accum[mi][ni] = 0.0f;

    const int K_tiled_num = (K + MOE_TILE_K - 1) / MOE_TILE_K;

    for (int K_tile_idx = 0; K_tile_idx < K_tiled_num; ++K_tile_idx) {
        const int k_tile_base = K_tile_idx * MOE_TILE_K;

        // ---- Load A tile ----
        for (int mtile_row_offset = 0; mtile_row_offset < MOE_MICRO_TILE_M; ++mtile_row_offset) {
            for (int tile_vec_col = threadIdx.x * 4;
                 tile_vec_col < MOE_TILE_K;
                 tile_vec_col += 4 * MOE_TPB_X)
            {
                int global_row = thread_global_row_base + mtile_row_offset;
                int tile_row   = thread_tile_row_base + mtile_row_offset;
                int global_vec_col = k_tile_base + tile_vec_col;

                if (global_row < M_e && global_vec_col + 3 < K) {
                    *reinterpret_cast<float4*>(&A_Tile[tile_row][tile_vec_col]) =
                        *reinterpret_cast<const float4*>(&A[global_row * K + global_vec_col]);
                } else {
#pragma unroll
                    for (int lane = 0; lane < 4; ++lane) {
                        int gcol = global_vec_col + lane;
                        A_Tile[tile_row][tile_vec_col + lane] =
                            (global_row < M_e && gcol < K) ? A[global_row * K + gcol] : 0.0f;
                    }
                }
            }
        }

        // ---- Load B tile (B^T) ----
        for (int mtile_row_offset = 0; mtile_row_offset < MOE_MICRO_TILE_M; ++mtile_row_offset) {
            for (int tile_vec_col = threadIdx.x * 4; tile_vec_col < MOE_TILE_K; tile_vec_col += 4 * MOE_TPB_X) {

                int tile_n_idx = thread_tile_row_base + mtile_row_offset;
                int tile_k_idx = tile_vec_col;

                int global_n_idx = block_global_col_base + tile_n_idx;
                int global_k_idx = k_tile_base + tile_k_idx;

                float4 val = {0.0f, 0.0f, 0.0f, 0.0f};

                if (global_n_idx < N && global_k_idx + 3 < K) {
                    val = *reinterpret_cast<const float4*>(
                        &B[global_n_idx * K + global_k_idx]);
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int kk = global_k_idx + i;
                        if (global_n_idx < N && kk < K)
                            reinterpret_cast<float*>(&val)[i] =
                                B[global_n_idx * K + kk];
                    }
                }

                B_Tile[tile_k_idx + 0][tile_n_idx] = val.x;
                B_Tile[tile_k_idx + 1][tile_n_idx] = val.y;
                B_Tile[tile_k_idx + 2][tile_n_idx] = val.z;
                B_Tile[tile_k_idx + 3][tile_n_idx] = val.w;
            }
        }

        __syncthreads();

        // ---- Compute ----
#pragma unroll
        for (int k = 0; k < MOE_TILE_K; ++k) {
            float bFrag[MOE_MICRO_TILE_N];
#pragma unroll
            for (int ni = 0; ni < MOE_MICRO_TILE_N; ++ni)
                bFrag[ni] = B_Tile[k][thread_tile_col_base + ni];

#pragma unroll
            for (int mi = 0; mi < MOE_MICRO_TILE_M; ++mi) {
                float aVal = A_Tile[thread_tile_row_base + mi][k];
#pragma unroll
                for (int ni = 0; ni < MOE_MICRO_TILE_N; ++ni)
                    accum[mi][ni] += aVal * bFrag[ni];
            }
        }

        __syncthreads();
    }

    // ---- Store ----
#pragma unroll
    for (int mi = 0; mi < MOE_MICRO_TILE_M; ++mi) {
        int globalRow = thread_global_row_base + mi;
        if (globalRow >= M_e) continue;
#pragma unroll
        for (int ni = 0; ni < MOE_MICRO_TILE_N; ++ni) {
            int globalCol = thread_global_col_base + ni;
            if (globalCol < N)
                C[globalRow * N + globalCol] = accum[mi][ni];
        }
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

} // namespace

// ============================================================================
// Tensor Operations - Basic operations on tensors
// ============================================================================

namespace tensor_ops {

// Matrix operations
void matmul(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream) {
    // a: (m, k), b: (k, n), c: (m, n)
    size_t m = a.size(0);
    size_t k = a.size(1);
    size_t n = b.size(1);
    
    dim3 blockDim(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y);
    dim3 gridDim((n + TILE_SIZE - 1) / TILE_SIZE, (m + TILE_SIZE - 1) / TILE_SIZE);
    CHECK_CUDA(cudaSetDevice(a.device_id()));
    sgemm_kernel<<<gridDim, blockDim, 0, stream>>>(a.data(), b.data(), c.data(),
                                   static_cast<int>(m), static_cast<int>(n), static_cast<int>(k));
    CHECK_CUDA(cudaGetLastError());
}

void matmul_transposed(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream) {
    // a: (m, k), b: (n, k), c: (m, n)  [c = a @ b^T]
    size_t m = a.size(0);
    size_t k = a.size(1);
    size_t n = b.size(0);
    
    dim3 blockDim(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y);
    dim3 gridDim((n + TILE_SIZE - 1) / TILE_SIZE, (m + TILE_SIZE - 1) / TILE_SIZE);
    CHECK_CUDA(cudaSetDevice(a.device_id()));
    sgemm_BT_kernel<<<gridDim, blockDim, 0, stream>>>(a.data(), b.data(), c.data(),
                                              static_cast<int>(m), static_cast<int>(n), static_cast<int>(k));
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
    dim3 blockDim(MOE_TPB_X, MOE_TPB_Y);
    dim3 gridDim((N + MOE_TILE_M - 1) / MOE_TILE_M,
                 (topk_total + MOE_TILE_N - 1) / MOE_TILE_N,
                 NUM_EXPERTS);
    moe_sgemm_BT_grouped_kernel<<<gridDim, blockDim, 0, stream>>>(
        A_packed,
        B_ptrs,
        C_packed,
        expert_offsets,
        expert_counts,
        K,
        N);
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
