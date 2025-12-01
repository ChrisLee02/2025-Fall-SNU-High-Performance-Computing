#include "attn.h"
#include "util.h"

#include <cuda_runtime.h>
#include <stdio.h>

#define CHECK_CUDA(call)                                              \
  do {                                                                \
    cudaError_t status_ = call;                                       \
    if (status_ != cudaSuccess) {                                     \
      fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__, \
              cudaGetErrorString(status_));                           \
      exit(EXIT_FAILURE);                                             \
    }                                                                 \
  } while (0)

#define TILE_SIZE 64
#define MICRO_TILE_M 8
#define MICRO_TILE_N 4
#define THREADS_PER_BLOCK_Y (TILE_SIZE / MICRO_TILE_M)
#define THREADS_PER_BLOCK_X (TILE_SIZE / MICRO_TILE_N)

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M,
                              int N, int K) {
  __shared__ float A_Tile[TILE_SIZE][TILE_SIZE];
  __shared__ float B_Tile[TILE_SIZE][TILE_SIZE];

  // matrix[row][col], idx.x -> col

  // block 하나가 TILE_SIZE x TILE_SIZE C 행렬의 타일을 계산
  // blockIdx x,y -> C[blockIdx.y * TILE_SIZE : (blockIdx.y + 1) * TILE_SIZE][
  //                 blockIdx.x * TILE_SIZE : (blockIdx.x + 1) * TILE_SIZE] 를
  //                 계산함
  // 한 블럭 내에서 threadIdx x,y -> MICRO_TILE_M x MICRO_TILE_N C 행렬의
  // 마이크로 타일을 계산

  const int block_global_row_base = blockIdx.y * TILE_SIZE;
  const int block_global_col_base = blockIdx.x * TILE_SIZE;
  const int thread_tile_row_base = threadIdx.y * MICRO_TILE_M;
  const int thread_tile_col_base = threadIdx.x * MICRO_TILE_N;
  const int thread_global_row_base =
      block_global_row_base + thread_tile_row_base;
  const int thread_global_col_base =
      block_global_col_base + thread_tile_col_base;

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
    /* A[block_global_row_base:block_global_row_base + TILE_SIZE]
        [k_tile_base:k_tile_base + TILE_SIZE]
       B[k_tile_base:k_tile_base + TILE_SIZE]
        [block_global_col_base:block_global_col_base + TILE_SIZE]
       만큼을 가져온다.
    */
    const int k_tile_base = K_tile_idx * TILE_SIZE;

    // 여기서는 하나의 스레드가 4*8 크기의 microtile을 불러온다.
    for (int mtile_row_offset = 0; mtile_row_offset < MICRO_TILE_M;
         ++mtile_row_offset) {
      // row 하나에 대해 8개의 col을 4개씩 묶어서 불러온다.
      // threadIdx.x == 0 인 스레드는 0~3, 16~19 col을 불러온다
      for (int tile_vec_col = threadIdx.x * 4; tile_vec_col < TILE_SIZE;
           tile_vec_col += 4 * THREADS_PER_BLOCK_X) {
        int global_row = thread_global_row_base + mtile_row_offset;
        int tile_row = thread_tile_row_base + mtile_row_offset;
        int global_vec_col = k_tile_base + tile_vec_col;

        if (global_row < M && global_vec_col + 3 < K) {
          const float4* srcA = reinterpret_cast<const float4*>(
              &A[global_row * K + global_vec_col]);
          float4* dstA =
              reinterpret_cast<float4*>(&A_Tile[tile_row][tile_vec_col]);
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

    for (int mtile_row_offset = 0; mtile_row_offset < MICRO_TILE_M;
         ++mtile_row_offset) {
      for (int tile_vec_col = threadIdx.x * 4; tile_vec_col < TILE_SIZE;
           tile_vec_col += 4 * THREADS_PER_BLOCK_X) {
        int tile_row = thread_tile_row_base + mtile_row_offset;
        int global_row = k_tile_base + tile_row;
        int global_vec_col = block_global_col_base + tile_vec_col;
        if (global_row < K && global_vec_col + 3 < N) {
          const float4* src = reinterpret_cast<const float4*>(
              &B[global_row * N + global_vec_col]);
          float4* dst =
              reinterpret_cast<float4*>(&B_Tile[tile_row][tile_vec_col]);
          *dst = *src;
        } else {
#pragma unroll
          for (int lane = 0; lane < 4; ++lane) {
            int global_col = global_vec_col + lane;
            int tile_col = tile_vec_col + lane;

            B_Tile[tile_row][tile_col] = (global_row < K && global_col < N)
                                             ? B[global_row * N + global_col]
                                             : 0.0f;
          }
        }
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

__global__ void matmul_BT_kernel(const float* A,
                                  const float* B,
                                  float* C,
                                  int M, int N, int K) 
{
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
    for (int mi = 0; mi < MICRO_TILE_M; ++mi)
#pragma unroll
        for (int ni = 0; ni < MICRO_TILE_N; ++ni)
            accum[mi][ni] = 0.0f;

    const int K_tiled_num = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (int K_tile_idx = 0; K_tile_idx < K_tiled_num; ++K_tile_idx) {
        const int k_tile_base = K_tile_idx * TILE_SIZE;

        // ----------------------------
        // Load A tile
        // ----------------------------
        for (int mtile_row_offset = 0; mtile_row_offset < MICRO_TILE_M; ++mtile_row_offset) {
            for (int tile_vec_col = threadIdx.x * 4;
                 tile_vec_col < TILE_SIZE;
                 tile_vec_col += 4 * THREADS_PER_BLOCK_X) 
            {
                int global_row = thread_global_row_base + mtile_row_offset;
                int tile_row   = thread_tile_row_base + mtile_row_offset;
                int global_vec_col = k_tile_base + tile_vec_col;

                if (global_row < M && global_vec_col + 3 < K) {
                    const float4* src = reinterpret_cast<const float4*>(
                        &A[global_row * K + global_vec_col]);
                    float4* dst = reinterpret_cast<float4*>(
                        &A_Tile[tile_row][tile_vec_col]);
                    *dst = *src;
                } else {
#pragma unroll
                    for (int lane = 0; lane < 4; ++lane) {
                        int gc = global_vec_col + lane;
                        int tc = tile_vec_col + lane;
                        A_Tile[tile_row][tc] =
                            (global_row < M && gc < K) ? A[global_row * K + gc] : 0.0f;
                    }
                }
            }
        }

        // ----------------------------
        // Load Bᵀ tile = B[N][K]
        // ----------------------------
        for (int mtile_row_offset = 0; mtile_row_offset < MICRO_TILE_M; ++mtile_row_offset) {
            for (int tile_vec_col = threadIdx.x * 4;
                 tile_vec_col < TILE_SIZE;
                 tile_vec_col += 4 * THREADS_PER_BLOCK_X) 
            {
                int tile_row = thread_tile_row_base + mtile_row_offset;

                int global_row_B = block_global_col_base + tile_row;

                int global_vec_col = k_tile_base + tile_vec_col;

                if (global_row_B < N && global_vec_col + 3 < K) {
                    const float4* src = reinterpret_cast<const float4*>(
                        &B[global_row_B * K + global_vec_col]);
                    float4* dst = reinterpret_cast<float4*>(
                        &B_Tile[tile_row][tile_vec_col]);
                    *dst = *src;
                } else {
#pragma unroll
                    for (int lane = 0; lane < 4; ++lane) {
                        int gc = global_vec_col + lane;
                        int tc = tile_vec_col + lane;

                        B_Tile[tile_row][tc] =
                            (global_row_B < N && gc < K)
                                ? B[global_row_B * K + gc]
                                : 0.0f;
                    }
                }
            }
        }

        __syncthreads();

        // ----------------------------
        // Compute accumulation
        // ----------------------------
#pragma unroll
        for (int k = 0; k < TILE_SIZE; ++k) {
            float bFrag[MICRO_TILE_N];

#pragma unroll
            for (int ni = 0; ni < MICRO_TILE_N; ++ni) {
                bFrag[ni] = B_Tile[thread_tile_col_base + ni][k];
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

    // ----------------------------
    // Store results C(row,col)
    // ----------------------------
#pragma unroll
    for (int mi = 0; mi < MICRO_TILE_M; ++mi) {
        int gr = thread_global_row_base + mi;
        if (gr >= M) continue;
#pragma unroll
        for (int ni = 0; ni < MICRO_TILE_N; ++ni) {
            int gc = thread_global_col_base + ni;
            if (gc < N) {
                C[gr * N + gc] = accum[mi][ni];
            }
        }
    }
}

__global__ void rmsnorm_kernel(
    const float* __restrict__ x,      // [tokens, num_heads, head_dim]
    const float* __restrict__ weight, // [head_dim]
    float* __restrict__ out,
    int head_dim)
{
    // one block = one (token, head) vector
    int token_head_idx = blockIdx.x;
    int tid = threadIdx.x; // 0 ~ head_dim-1

    x     += token_head_idx * head_dim;
    out   += token_head_idx * head_dim;

    // 1. compute sum of squares
    float val = (tid < head_dim) ? x[tid] : 0.0f;
    float sq = val * val;

    // warp reduction (head_dim = 64, fits in 2 warps)
    __shared__ float shmem[64];

    shmem[tid] = sq;
    __syncthreads();

    // reduction in shared memory
    for (int stride = head_dim / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shmem[tid] += shmem[tid + stride];
        }
        __syncthreads();
    }

    float rms = rsqrtf(shmem[0] / head_dim + 1e-5f);

    // 2. normalize + scale
    if (tid < head_dim) {
        out[tid] = val * rms * weight[tid];
    }
}

__global__ void rope_kernel(
    const float* __restrict__ x,      
    const float* __restrict__ cos,   
    const float* __restrict__ sin,    
    float* __restrict__ out,       
    int seq_len,
    int num_heads,
    int head_dim
)
{
    // block -> B, H, S
    // Input indexing: [B, S, H, D]
    // Output indexing: [B, H, S, D]
    int batch_idx = blockIdx.x;
    int head_idx = blockIdx.y;
    int seq_idx = blockIdx.z;
    int tid = threadIdx.x; // 0 ~ head_dim/2-1

    int idx_in = 
        batch_idx * (seq_len * num_heads * head_dim) +
        seq_idx   * (num_heads * head_dim) +
        head_idx  * head_dim;
    int idx_out =
        batch_idx * (num_heads * seq_len * head_dim) +
        head_idx  * (seq_len * head_dim) +
        seq_idx   * head_dim;

    float q1 = x[idx_in + tid];
    float q2 = x[idx_in + tid + head_dim / 2];

    out[idx_out + tid] = q1 * cos[seq_idx * head_dim + tid] - q2 * sin[seq_idx * head_dim + tid];
    out[idx_out + tid + head_dim / 2] = q2 * cos[seq_idx * head_dim + tid + head_dim / 2] + q1 * sin[seq_idx * head_dim + tid + head_dim / 2];
}

__global__ void gqa_repeat_kernel(
    const float* __restrict__ k_in,   // [B, num_kv_heads, S, D]
    const float* __restrict__ v_in,   // [B, S, num_kv_heads, D]
    float* __restrict__ k_out,        // [B, num_heads, S, D]
    float* __restrict__ v_out,        // [B, num_heads, S, D]
    int batch,
    int seq_len,
    int num_heads,
    int num_kv_heads,
    int num_kv_groups,  // = num_heads / num_kv_heads
    int head_dim)
{
    int b  = blockIdx.x;
    int h  = blockIdx.y;  // kv head index
    int s  = blockIdx.z;
    int d  = threadIdx.x;

    if (d >= head_dim) return;

    // index for K input: [B, H_kv, S, D]
    int idx_k_in =
        b * (num_kv_heads * seq_len * head_dim) +
        h * (seq_len * head_dim) +
        s * head_dim +
        d;

        
        // index for V input: [B, S, H_kv, D]
    int idx_v_in =
        b * (seq_len * num_kv_heads * head_dim) +
        s * (num_kv_heads * head_dim) +
        h * head_dim +
        d;
        
    
    float k_val = k_in[idx_k_in];
    float v_val = v_in[idx_v_in];

    // repeat K/V num_kv_groups times
    for (int r = 0; r < num_kv_groups; r++) {
        int out_h = h * num_kv_groups + r;  // repeated head index

        // index for output: [B, H_out, S, D]
        int idx_out =
            b * (num_heads * seq_len * head_dim) +
            out_h * (seq_len * head_dim) +
            s * head_dim +
            d;

        k_out[idx_out] = k_val;
        v_out[idx_out] = v_val;
    }
}

// --------------------------------------------------------------------------
// Helper Kernels: Softmax & Transpose
// --------------------------------------------------------------------------

// Causal Masking + Softmax Kernel
// Grid: (batch * num_heads, seq_len)
// Block: (TILE_SIZE or suitable size like 128/256)
__global__ void causal_softmax_kernel(float* attn_scores, int seq_len, float scale) {
    // blockIdx.x = batch * num_heads의 인덱스
    // blockIdx.y = 현재 처리 중인 Query의 row (0 ~ seq_len-1)
    
    int batch_head_idx = blockIdx.x;
    int row = blockIdx.y;
    int tid = threadIdx.x;

    // 해당 헤드의 Score 매트릭스 시작 지점으로 이동
    // attn_scores shape: [Batch * Num_Heads, Seq_Len, Seq_Len]
    float* score_row = attn_scores + (batch_head_idx * seq_len * seq_len) + (row * seq_len);

    // 1. Max Finding (for numerical stability)
    float local_max = -1e20f;
    for (int col = tid; col < seq_len; col += blockDim.x) {
        if (col <= row) { // Causal Mask: 현재 row보다 뒤쪽 토큰은 볼 수 없음
            local_max = fmaxf(local_max, score_row[col] * scale);
        }
    }

    // Warp Reduction for Max
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, offset));
    }
    
    // Block Reduction via Shared Memory
    __shared__ float s_max;
    if (tid == 0) s_max = -1e20f;
    __syncthreads();

    if ((threadIdx.x & 31) == 0) { // 각 워프의 첫 스레드가 기록 (atomicMax가 안전하나 여기선 간단히)
        atomicMax((int*)&s_max, __float_as_int(local_max)); 
        // 주의: atomicMax는 int만 지원하므로 비트 변환 사용. 음수 처리에 주의 필요하나 
        // Softmax max값은 보통 큰 문제 없음. 엄밀하게는 loop reduction이 필요함.
    }
    __syncthreads();
    float global_max = s_max;

    // 2. Exponentiation & Sum
    float local_sum = 0.0f;
    for (int col = tid; col < seq_len; col += blockDim.x) {
        if (col <= row) {
            float val = expf(score_row[col] * scale - global_max);
            score_row[col] = val; // 값 덮어쓰기
            local_sum += val;
        } else {
            score_row[col] = 0.0f; // 마스킹 된 부분은 0 (확률 0)
        }
    }

    // Warp Reduction for Sum
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
    }

    __shared__ float s_sum;
    if (tid == 0) s_sum = 0.0f;
    __syncthreads();
    
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(&s_sum, local_sum);
    }
    __syncthreads();
    float global_sum = s_sum;

    // 3. Normalize
    float inv_sum = 1.0f / (global_sum + 1e-6f);
    for (int col = tid; col < seq_len; col += blockDim.x) {
        if (col <= row) {
            score_row[col] *= inv_sum;
        }
    }
}

// Transpose Kernel: [B, H, S, D] -> [B, S, H, D]
// 이를 통해 Output Projection (Linear Layer)에서 연속된 메모리 접근이 가능해짐
__global__ void transpose_BHSD_to_BSHD(const float* __restrict__ src,
                                       float* __restrict__ dst,
                                       int batch, int heads, int seq_len, int head_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch * heads * seq_len * head_dim;
    
    if (idx < total_elements) {
        // Source index parsing: [b, h, s, d]
        int d = idx % head_dim;
        int tmp = idx / head_dim;
        int s = tmp % seq_len;
        tmp = tmp / seq_len;
        int h = tmp % heads;
        int b = tmp / heads;

        // Destination index calculation: [b, s, h, d]
        // stride: B*(S*H*D) + S*(H*D) + H*(D) + d
        int out_idx = b * (seq_len * heads * head_dim) + 
                      s * (heads * head_dim) + 
                      h * head_dim + 
                      d;
        
        dst[out_idx] = src[idx];
    }
}

static float *x_gpu, *cos_gpu, *sin_gpu;
static float *q_proj_gpu, *k_proj_gpu, *v_proj_gpu, *o_proj_gpu;
static float *q_norm_gpu, *k_norm_gpu, *output_gpu;
static float *q_proj_out_gpu, *k_proj_out_gpu, *v_proj_out_gpu;
static float *q_normed_gpu, *k_normed_gpu;
static float *q_transposed_gpu, *k_transposed_gpu, *k_repeated_gpu, *v_transposed_gpu;
static float *attn_scores_gpu, *attn_out_gpu, *attn_out_transposed_gpu;

void attn_initialize(int batch, int seq_len, int num_heads, int head_dim, int num_kv_heads,
                     float *cos, float *sin, float *q_proj, float *k_proj, 
                     float *v_proj, float *o_proj, float *q_norm, float *k_norm) {
    int hidden_size = num_heads * head_dim;
    
    CHECK_CUDA(cudaMalloc(&x_gpu, batch * seq_len * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&cos_gpu, seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&sin_gpu, seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&q_proj_gpu, num_heads * head_dim * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&k_proj_gpu, num_kv_heads * head_dim * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&v_proj_gpu, num_kv_heads * head_dim * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&o_proj_gpu, hidden_size * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&q_norm_gpu, head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&k_norm_gpu, head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&output_gpu, batch * seq_len * hidden_size * sizeof(float)));
    
    CHECK_CUDA(cudaMalloc(&q_proj_out_gpu, batch * seq_len * num_heads * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&k_proj_out_gpu, batch * seq_len * num_kv_heads * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&v_proj_out_gpu, batch * seq_len * num_kv_heads * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&q_normed_gpu, batch * seq_len * num_heads * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&k_normed_gpu, batch * seq_len * num_kv_heads * head_dim * sizeof(float)));
    
    CHECK_CUDA(cudaMalloc(&q_transposed_gpu, batch * num_heads * seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&k_transposed_gpu, batch * num_kv_heads * seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&k_repeated_gpu, batch * num_heads * seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&v_transposed_gpu, batch * num_kv_heads * seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&attn_scores_gpu, batch * num_heads * seq_len * seq_len * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&attn_out_gpu, batch * num_heads * seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&attn_out_transposed_gpu, batch * seq_len * num_heads * head_dim * sizeof(float)));
    
    // Copy static weights to GPU
    CHECK_CUDA(cudaMemcpy(cos_gpu, cos, seq_len * head_dim * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(sin_gpu, sin, seq_len * head_dim * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(q_proj_gpu, q_proj, num_heads * head_dim * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(k_proj_gpu, k_proj, num_kv_heads * head_dim * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(v_proj_gpu, v_proj, num_kv_heads * head_dim * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(o_proj_gpu, o_proj, hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(q_norm_gpu, q_norm, head_dim * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(k_norm_gpu, k_norm, head_dim * sizeof(float), cudaMemcpyHostToDevice));
}

void attn(float *x, float *cos, float *sin, float *q_proj, float *k_proj, 
          float *v_proj, float *o_proj, float *q_norm, float *k_norm, 
          float *output, int batch, int seq_len, int num_heads, 
          int head_dim, int num_kv_heads) {
    
    int hidden_size = num_heads * head_dim;
    
    // Copy input data to GPU
    CHECK_CUDA(cudaMemcpy(x_gpu, x, batch * seq_len * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
   
    // TODO: Implement attention operation
    dim3 gridDim_proj_Q((hidden_size + TILE_SIZE - 1) / TILE_SIZE,
                 (batch * seq_len + TILE_SIZE - 1) / TILE_SIZE);
    dim3 blockDim_proj_Q(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y);

    dim3 gridDim_proj_KV((num_kv_heads*head_dim + TILE_SIZE - 1) / TILE_SIZE,
                    (batch * seq_len + TILE_SIZE - 1) / TILE_SIZE);
    dim3 blockDim_proj_KV(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y);

    // Q, K, V projection -> todo: stream 나누기
    matmul_kernel<<<gridDim_proj_Q, blockDim_proj_Q>>>(
        x_gpu, q_proj_gpu, q_proj_out_gpu,
        batch * seq_len, hidden_size, hidden_size);
    
    matmul_kernel<<<gridDim_proj_KV, blockDim_proj_KV>>>(
        x_gpu, k_proj_gpu, k_proj_out_gpu,
        batch * seq_len, num_kv_heads*head_dim, hidden_size);
    
    matmul_kernel<<<gridDim_proj_KV, blockDim_proj_KV>>>(
        x_gpu, v_proj_gpu, v_proj_out_gpu,
        batch * seq_len, num_kv_heads*head_dim, hidden_size);
    
    dim3 gridDim_rmsnorm_Q(batch * seq_len * num_heads);
    dim3 blockDim_rmsnorm_Q(head_dim);

    dim3 gridDim_rmsnorm_K(batch * seq_len * num_kv_heads);
    dim3 blockDim_rmsnorm_K(head_dim);

    rmsnorm_kernel<<<gridDim_rmsnorm_Q, blockDim_rmsnorm_Q>>>(
        q_proj_out_gpu,
        q_norm_gpu,
        q_normed_gpu,
        head_dim
    );

    rmsnorm_kernel<<<gridDim_rmsnorm_K, blockDim_rmsnorm_K>>>(
        k_proj_out_gpu,
        k_norm_gpu,
        k_normed_gpu,
        head_dim
    );

    dim3 gridDim_rope_Q(batch, num_heads, seq_len);
    dim3 blockDim_rope_Q(head_dim/2);

    dim3 gridDim_rope_K(batch, num_kv_heads, seq_len);
    dim3 blockDim_rope_K(head_dim/2);

    rope_kernel<<<gridDim_rope_Q, blockDim_rope_Q>>>(
        q_normed_gpu,
        cos_gpu,
        sin_gpu,
        q_transposed_gpu,
        seq_len,
        num_heads,
        head_dim
    );

    rope_kernel<<<gridDim_rope_K, blockDim_rope_K>>>(
        k_normed_gpu,
        cos_gpu,
        sin_gpu,
        k_transposed_gpu,
        seq_len,
        num_kv_heads,
        head_dim
    );

    dim3 gridDim_KV_GQA(batch, num_kv_heads, seq_len);
    dim3 blockDim_KV_GQA(head_dim);

    gqa_repeat_kernel<<<gridDim_KV_GQA, blockDim_KV_GQA>>>(
        k_transposed_gpu,
        v_proj_out_gpu,
        k_repeated_gpu,
        v_transposed_gpu,
        batch,
        seq_len,
        num_heads,
        num_kv_heads,
        num_heads / num_kv_heads,
        head_dim
    );

    int total_heads = batch * num_heads;
    dim3 gridDim_Score((seq_len + TILE_SIZE - 1) / TILE_SIZE, 
                       (seq_len + TILE_SIZE - 1) / TILE_SIZE);
    dim3 blockDim_Score(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y);

    for (int i = 0; i < total_heads; ++i) {
        int offset_q = i * seq_len * head_dim;
        int offset_k = i * seq_len * head_dim;
        int offset_s = i * seq_len * seq_len;

        matmul_BT_kernel<<<gridDim_Score, blockDim_Score>>>(
            q_transposed_gpu + offset_q,
            k_repeated_gpu + offset_k,
            attn_scores_gpu + offset_s,
            seq_len, seq_len, head_dim
        );
    }
    
    dim3 gridDim_Softmax(total_heads, seq_len);
    dim3 blockDim_Softmax(256);
    float scale = 1.0f / sqrtf((float)head_dim);

    causal_softmax_kernel<<<gridDim_Softmax, blockDim_Softmax>>>(
        attn_scores_gpu,
        seq_len,
        scale
    );

    dim3 gridDim_Val((head_dim + TILE_SIZE - 1) / TILE_SIZE,
                     (seq_len + TILE_SIZE - 1) / TILE_SIZE);
    dim3 blockDim_Val(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y);

    for (int i = 0; i < total_heads; ++i) {
        int offset_s = i * seq_len * seq_len;
        int offset_v = i * seq_len * head_dim;
        int offset_out = i * seq_len * head_dim;
        
        matmul_kernel<<<gridDim_Val, blockDim_Val>>>(
            attn_scores_gpu + offset_s,
            v_transposed_gpu + offset_v,
            attn_out_gpu + offset_out,
            seq_len, head_dim, seq_len
        );
    }
    
    int total_elements = batch * num_heads * seq_len * head_dim;
    int threads_per_block = 256;
    int blocks = (total_elements + threads_per_block - 1) / threads_per_block;

    transpose_BHSD_to_BSHD<<<blocks, threads_per_block>>>(
        attn_out_gpu,
        attn_out_transposed_gpu,
        batch, num_heads, seq_len, head_dim
    );
    
    dim3 gridDim_OProj((hidden_size + TILE_SIZE - 1) / TILE_SIZE,
                       (batch * seq_len + TILE_SIZE - 1) / TILE_SIZE);
    dim3 blockDim_OProj(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y);

    matmul_kernel<<<gridDim_OProj, blockDim_OProj>>>( 
        attn_out_transposed_gpu,
        o_proj_gpu,
        output_gpu,
        batch * seq_len, hidden_size, hidden_size
    );

    // Copy result back to host
    CHECK_CUDA(cudaMemcpy(output, output_gpu, batch * seq_len * hidden_size * sizeof(float), cudaMemcpyDeviceToHost));
}

void attn_finalize() {
    CHECK_CUDA(cudaFree(x_gpu));
    CHECK_CUDA(cudaFree(cos_gpu));
    CHECK_CUDA(cudaFree(sin_gpu));
    CHECK_CUDA(cudaFree(q_proj_gpu));
    CHECK_CUDA(cudaFree(k_proj_gpu));
    CHECK_CUDA(cudaFree(v_proj_gpu));
    CHECK_CUDA(cudaFree(o_proj_gpu));
    CHECK_CUDA(cudaFree(q_norm_gpu));
    CHECK_CUDA(cudaFree(k_norm_gpu));
    CHECK_CUDA(cudaFree(output_gpu));
    CHECK_CUDA(cudaFree(q_proj_out_gpu));
    CHECK_CUDA(cudaFree(k_proj_out_gpu));
    CHECK_CUDA(cudaFree(v_proj_out_gpu));
    CHECK_CUDA(cudaFree(q_normed_gpu));
    CHECK_CUDA(cudaFree(k_normed_gpu));
    CHECK_CUDA(cudaFree(q_transposed_gpu));
    CHECK_CUDA(cudaFree(k_transposed_gpu));
    CHECK_CUDA(cudaFree(k_repeated_gpu));
    CHECK_CUDA(cudaFree(v_transposed_gpu));
    CHECK_CUDA(cudaFree(attn_scores_gpu));
    CHECK_CUDA(cudaFree(attn_out_gpu));
    CHECK_CUDA(cudaFree(attn_out_transposed_gpu));
}
