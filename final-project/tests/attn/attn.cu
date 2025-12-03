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

#define TILE_SIZE 32

__global__ void matmul_kernel(const float* A, const float* B, float* C,
                              int M, int N, int K) {
    __shared__ float A_Tile[TILE_SIZE][TILE_SIZE];
    __shared__ float B_Tile[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float sum = 0.0f;

    for (int t = 0; t < (K + TILE_SIZE - 1) / TILE_SIZE; t++) {
        int A_col = t * TILE_SIZE + threadIdx.x;
        int B_row = t * TILE_SIZE + threadIdx.y;

        if (row < M && A_col < K)
            A_Tile[threadIdx.y][threadIdx.x] = A[row * K + A_col];
        else
            A_Tile[threadIdx.y][threadIdx.x] = 0.0f;

        if (col < N && B_row < K)
            B_Tile[threadIdx.y][threadIdx.x] = B[B_row * N + col];
        else
            B_Tile[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        for (int k = 0; k < TILE_SIZE; k++) {
            sum += A_Tile[threadIdx.y][k] * B_Tile[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < M && col < N)
        C[row * N + col] = sum;
}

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


__global__ void rmsnorm_kernel(
    const float* __restrict__ x,      
    const float* __restrict__ norm_weight, 
    float* __restrict__ out,
    int head_dim)
{
    int token_head_idx = blockIdx.x;
    int tid = threadIdx.x; 
    
    x     += token_head_idx * head_dim;
    out   += token_head_idx * head_dim;

    float val = (tid < head_dim) ? x[tid] : 0.0f;
    float sq = val * val;

    __shared__ float shmem[64];

    shmem[tid] = sq;
    __syncthreads();

    for (int stride = head_dim / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shmem[tid] += shmem[tid + stride];
        }
        __syncthreads();
    }

    float rms = rsqrtf(shmem[0] / head_dim + 1e-5f);

    if (tid < head_dim) {
        out[tid] = val * rms * norm_weight[tid];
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
    int batch_idx = blockIdx.x;
    int head_idx = blockIdx.y;
    int seq_idx = blockIdx.z;
    int tid = threadIdx.x;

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
    const float* __restrict__ k_in,  
    const float* __restrict__ v_in,  
    float* __restrict__ k_out,       
    float* __restrict__ v_out,      
    int batch,
    int seq_len,
    int num_heads,
    int num_kv_heads,
    int num_kv_groups,
    int head_dim)
{
    int b = blockIdx.x;  
    int out_h = blockIdx.y;
    int s = blockIdx.z;   
    int d = threadIdx.x;

    if (d >= head_dim) return;

    int kv_h = out_h / num_kv_groups;

    /* 
        int idx_in = 
            b * num_kv_heads * seq_len * head_dim + 
            h * seq_len * head_dim + 
            s * head_dim + 
            d;
        int idx_out = 
            b * num_heads * seq_len * head_dim + 
            out_h * seq_len * head_dim + 
            s * head_dim + 
            d;

        k_repeated[idx_out] = k[idx_in];
                        
        int v_idx_in = 
            b * seq_len * num_kv_heads * head_dim + 
            s * num_kv_heads * head_dim + 
            h * head_dim + 
            d;
        v_repeated[idx_out] = v_proj_out[v_idx_in];
    */
    int idx_k_in =
        b * (num_kv_heads * seq_len * head_dim) +
        kv_h * (seq_len * head_dim) +
        s * head_dim +
        d;

    int idx_v_in =
        b * (seq_len * num_kv_heads * head_dim) +
        s * (num_kv_heads * head_dim) +
        kv_h * head_dim +
        d;
    
    int idx_out =
        b * (num_heads * seq_len * head_dim) +
        out_h * (seq_len * head_dim) +
        s * head_dim +
        d;

    float k_val = k_in[idx_k_in];
    float v_val = v_in[idx_v_in];

    k_out[idx_out] = k_val;
    v_out[idx_out] = v_val;
}

__global__ void apply_scale_kernel(
    float* scores,
    int seq_len,
    float scale)
{
    int head = blockIdx.x;
    int row  = blockIdx.y;
    int col  = threadIdx.x + blockDim.x * blockIdx.z;

    if (col >= seq_len) return;

    int idx = 
        head * seq_len * seq_len +
        row  * seq_len +
        col;
    
    scores[idx] *= scale;
}

__global__ void causal_softmax_kernel(
    float* scores,
    int seq_len)
{
    int bh = blockIdx.x;   
    int row = blockIdx.y; 
    int tid = threadIdx.x;

    int base_idx = 
        bh * seq_len * seq_len +
        row * seq_len;

    for (int j = tid; j < seq_len; j += blockDim.x) {
        if (j > row)
            scores[base_idx + j] = -INFINITY;
    }
    __syncthreads();

    __shared__ float s_max;

    if (tid == 0) {
        float max_val = scores[base_idx + 0];
        for (int j = 1; j < seq_len; j++) {
            if (scores[base_idx + j] > max_val)
                max_val = scores[base_idx + j];
        }
        s_max = max_val;
    }
    __syncthreads();

    float max_val = s_max;

    __shared__ float s_sum;

    if (tid == 0) {
        float sum = 0.0f;
        for (int j = 0; j < seq_len; j++) {
            float v = expf(scores[base_idx + j] - max_val);
            scores[base_idx + j] = v;
            sum += v;
        }
        s_sum = sum;
    }
    __syncthreads();

    float sum = s_sum;
    float inv_sum = 1.0f / (sum + 1e-6f);

    
    for (int j = tid; j < seq_len; j += blockDim.x) {
        scores[base_idx + j] *= inv_sum;
    }
}

__global__ void transpose_BHSD_to_BSHD(const float* __restrict__ src,
                                       float* __restrict__ dst,
                                       int batch, int heads, int seq_len, int head_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch * heads * seq_len * head_dim;
    
    if (idx < total_elements) {
        int d = idx % head_dim;
        int tmp = idx / head_dim;
        int s = tmp % seq_len;
        tmp = tmp / seq_len;
        int h = tmp % heads;
        int b = tmp / heads;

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
    CHECK_CUDA(cudaMalloc(&v_transposed_gpu, batch * num_heads * seq_len * head_dim * sizeof(float)));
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
   
    dim3 gridDim_proj_Q((hidden_size + TILE_SIZE - 1) / TILE_SIZE,
                 (batch * seq_len + TILE_SIZE - 1) / TILE_SIZE);
    dim3 blockDim_proj_Q(TILE_SIZE, TILE_SIZE);

    dim3 gridDim_proj_KV((num_kv_heads*head_dim + TILE_SIZE - 1) / TILE_SIZE,
                    (batch * seq_len + TILE_SIZE - 1) / TILE_SIZE);
    dim3 blockDim_proj_KV(TILE_SIZE, TILE_SIZE);

    // Q, K, V projection -> todo: stream 나누기
    // X: batch * seq_len * hidden_size
    // W: num_heads * head_dim * hidden_size 
    // X를 (batch * seq_len) * hidden_size 로 보고
    // W를 (num_heads * head_dim) * hidden_size 로 본다
    // 그러면 결과인 Q는 (batch * seq_len) * (num_heads * head_dim) 크기의 행렬이 된다.
    // Q = X*Wq^T
    // K = X*Wk^T
    // V = X*Wv^T
    matmul_BT_kernel<<<gridDim_proj_Q, blockDim_proj_Q>>>(
        x_gpu, q_proj_gpu, q_proj_out_gpu,
        batch * seq_len, hidden_size, hidden_size);
    
    matmul_BT_kernel<<<gridDim_proj_KV, blockDim_proj_KV>>>(
        x_gpu, k_proj_gpu, k_proj_out_gpu,
        batch * seq_len, num_kv_heads*head_dim, hidden_size);
    
    matmul_BT_kernel<<<gridDim_proj_KV, blockDim_proj_KV>>>(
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


    dim3 gridDim_KV_GQA(batch, num_heads, seq_len);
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
    dim3 blockDim_Score(TILE_SIZE, TILE_SIZE);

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

    float scale = 1.0f / sqrtf((float)head_dim);

    // attn score는 [B*H, S, S] 형태
    dim3 grid_scale(total_heads, seq_len, (seq_len + 255) / 256);
    dim3 block_scale(256);

    apply_scale_kernel<<<grid_scale, block_scale>>>(
        attn_scores_gpu, seq_len, scale
    );

    dim3 gridDim_Softmax(total_heads, seq_len);
    dim3 blockDim_Softmax(256);
    causal_softmax_kernel<<<gridDim_Softmax, blockDim_Softmax>>>(
        attn_scores_gpu,
        seq_len
    );

    dim3 gridDim_Val((head_dim + TILE_SIZE - 1) / TILE_SIZE,
                     (seq_len + TILE_SIZE - 1) / TILE_SIZE);
    dim3 blockDim_Val(TILE_SIZE, TILE_SIZE);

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
    dim3 blockDim_OProj(TILE_SIZE, TILE_SIZE);

    matmul_BT_kernel<<<gridDim_OProj, blockDim_OProj>>>( 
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
