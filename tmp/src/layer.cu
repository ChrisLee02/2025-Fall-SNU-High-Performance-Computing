#include "layer.h"
#include <algorithm>
#include <cmath>
#include <cfloat>
#include <vector>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

namespace {

constexpr int BLOCK = 256;
constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;

__device__ inline float h2f(scalar_t h) { return __half2float(h); }
__device__ inline scalar_t f2h(float f) { return __float2half(f); }

__global__ void add_kernel(const scalar_t* a, const scalar_t* b, scalar_t* c, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) c[idx] = __hadd(a[idx], b[idx]);
}

__global__ void add_scalar_kernel(const scalar_t* a, float b, scalar_t* c, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    scalar_t hb = f2h(b);
    if (idx < n) c[idx] = __hadd(a[idx], hb);
}

__global__ void mul_kernel(const scalar_t* a, const scalar_t* b, scalar_t* c, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) c[idx] = __hmul(a[idx], b[idx]);
}

__global__ void mul_scalar_kernel(const scalar_t* a, float b, scalar_t* c, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    scalar_t hb = f2h(b);
    if (idx < n) c[idx] = __hmul(a[idx], hb);
}

__global__ void sigmoid_kernel(const scalar_t* x, scalar_t* y, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n){
        float v = h2f(x[idx]);
        y[idx] = f2h(1.0f / (1.0f + expf(-v)));
    }
}

__global__ void silu_kernel(const scalar_t* x, scalar_t* y, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = h2f(x[idx]);
        float inv = 1.0f / (1.0f + expf(-v));
        y[idx] = f2h(v * inv);
    }
}

__global__ void softmax_kernel(const float* x, float* y, int inner_size) {
    extern __shared__ float sh[];
    float* maxbuf = sh;
    float* sumbuf = sh + blockDim.x;

    int row = blockIdx.x;
    const float* row_ptr = x + static_cast<size_t>(row) * inner_size;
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
        float v = expf(row_ptr[j] - row_max) * row_sum_inv;
        y[row * inner_size + j] = v;
    }
}

__global__ void rms_norm_kernel(const scalar_t* x, const float* weight, scalar_t* y,
                                size_t hidden_size, float eps, size_t outer) {
    extern __shared__ float sh[];
    (void)outer;
    size_t row = blockIdx.x;
    const scalar_t* row_ptr = x + row * hidden_size;
    float* reduce = sh;

    float sum = 0.0f;
    for (size_t i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float v = h2f(row_ptr[i]);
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
        y[row * hidden_size + i] = f2h((h2f(row_ptr[i]) * rms_inv) * weight[i]);
    }
}

__global__ void rope_kernel(scalar_t* q, const scalar_t* cos, const scalar_t* sin,
                            size_t batch, size_t heads, size_t seq, size_t head_dim) {
    size_t half_dim = head_dim >> 1;
    size_t s = blockIdx.x;      // sequence dimension
    size_t h = blockIdx.y;      // head dimension
    size_t b = blockIdx.z;      // batch dimension

    for (size_t d = threadIdx.x; d < half_dim; d += blockDim.x) {
        size_t base = ((b * heads + h) * seq + s) * head_dim;
        float q1 = h2f(q[base + d]);
        float q2 = h2f(q[base + d + half_dim]);
        float cos1 = h2f(cos[s * head_dim + d]);
        float sin1 = h2f(sin[s * head_dim + d]);
        float cos2 = h2f(cos[s * head_dim + d + half_dim]);
        float sin2 = h2f(sin[s * head_dim + d + half_dim]);
        q[base + d] = f2h(q1 * cos1 - q2 * sin1);
        q[base + d + half_dim] = f2h(q2 * cos2 + q1 * sin2);
    }
}

__global__ void rope_table_kernel(size_t head_dim, size_t max_seq_len, float theta,
                                  scalar_t* cos, scalar_t* sin, const float* inv_freq) {
    (void)theta;
    size_t half_dim = head_dim >> 1;
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t pos = idx / half_dim;
    size_t d = idx - pos * half_dim;
    if (pos >= max_seq_len || d >= half_dim) return;

    float angle = static_cast<float>(pos) * inv_freq[d];
    float c = cosf(angle);
    float s = sinf(angle);
    size_t base = pos * head_dim;
    cos[base + d] = f2h(c);
    cos[base + d + half_dim] = f2h(c);
    sin[base + d] = f2h(s);
    sin[base + d + half_dim] = f2h(s);
}

__global__ void repeat_kv_kernel(const scalar_t* x, scalar_t* y, size_t batch, size_t heads,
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

__global__ void conv1d_kernel(const scalar_t* x, const scalar_t* weight, const scalar_t* bias,
                              scalar_t* y, size_t batch, size_t channels,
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
            sum += h2f(x[in_idx]) * h2f(weight[c * kernel_size + k]);
        }
    }
    if (bias) sum += h2f(bias[c]);
    y[idx] = f2h(sum);
}

__global__ void transpose3d_kernel(const scalar_t* src, scalar_t* dst,
                                   size_t dim0, size_t dim1, size_t dim2) {
    size_t k = blockIdx.x * blockDim.x + threadIdx.x;
    size_t j = blockIdx.y;
    size_t i = blockIdx.z;
    if (k >= dim2 || j >= dim1 || i >= dim0) return;

    size_t src_idx = (i * dim1 + j) * dim2 + k;
    size_t dst_idx = (i * dim2 + k) * dim1 + j;
    dst[dst_idx] = src[src_idx];
}

__global__ void transpose4d_12_kernel(const scalar_t* src, scalar_t* dst,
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

template<bool TransposedB>
__global__ void wmma_gemm_kernel(const scalar_t* A, const scalar_t* B, scalar_t* C,
                                 int M, int N, int K) {
    int tile_m = blockIdx.y;
    int tile_n = blockIdx.x;
    int row = tile_m * WMMA_M;
    int col = tile_n * WMMA_N;

    __shared__ scalar_t As[WMMA_M * WMMA_K];
    __shared__ scalar_t Bs[WMMA_K * WMMA_N];
    __shared__ float Cs[WMMA_M * WMMA_N];

    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    int lane = threadIdx.x;
    int tile_k_count = (K + WMMA_K - 1) / WMMA_K;

    for (int tk = 0; tk < tile_k_count; ++tk) {
        for (int idx = lane; idx < WMMA_M * WMMA_K; idx += blockDim.x) {
            int r = idx / WMMA_K;
            int c = idx % WMMA_K;
            int gr = row + r;
            int gc = tk * WMMA_K + c;
            As[idx] = (gr < M && gc < K) ? A[gr * K + gc] : f2h(0.0f);
        }
        for (int idx = lane; idx < WMMA_K * WMMA_N; idx += blockDim.x) {
            int r = idx / WMMA_N;
            int c = idx % WMMA_N;
            int gk = tk * WMMA_K + r;
            int gn = col + c;
            scalar_t v = f2h(0.0f);
            if (TransposedB) {
                if (gk < K && gn < N) v = B[gn * K + gk];  // B is stored as (N, K)
            } else {
                if (gk < K && gn < N) v = B[gk * N + gn];  // B is stored as (K, N)
            }
            Bs[idx] = v;
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, scalar_t, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, scalar_t, wmma::row_major> b_frag;

        wmma::load_matrix_sync(a_frag, As, WMMA_K);
        wmma::load_matrix_sync(b_frag, Bs, WMMA_N);
        wmma::mma_sync(acc, a_frag, b_frag, acc);

        __syncthreads();
    }

    wmma::store_matrix_sync(Cs, acc, WMMA_N, wmma::mem_row_major);
    for (int idx = lane; idx < WMMA_M * WMMA_N; idx += blockDim.x) {
        int r = idx / WMMA_N;
        int c = idx % WMMA_N;
        int gr = row + r;
        int gc = col + c;
        if (gr < M && gc < N) {
            C[gr * N + gc] = f2h(Cs[idx]);
        }
    }
}

template<bool TransposedB>
__global__ void wmma_gemm_kernel_fp32_out(const scalar_t* A, const scalar_t* B, float* C,
                                          int M, int N, int K) {
    int tile_m = blockIdx.y;
    int tile_n = blockIdx.x;
    int row = tile_m * WMMA_M;
    int col = tile_n * WMMA_N;

    __shared__ scalar_t As[WMMA_M * WMMA_K];
    __shared__ scalar_t Bs[WMMA_K * WMMA_N];
    __shared__ float Cs[WMMA_M * WMMA_N];

    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    int lane = threadIdx.x;
    int tile_k_count = (K + WMMA_K - 1) / WMMA_K;

    for (int tk = 0; tk < tile_k_count; ++tk) {
        for (int idx = lane; idx < WMMA_M * WMMA_K; idx += blockDim.x) {
            int r = idx / WMMA_K;
            int c = idx % WMMA_K;
            int gr = row + r;
            int gc = tk * WMMA_K + c;
            As[idx] = (gr < M && gc < K) ? A[gr * K + gc] : f2h(0.0f);
        }
        for (int idx = lane; idx < WMMA_K * WMMA_N; idx += blockDim.x) {
            int r = idx / WMMA_N;
            int c = idx % WMMA_N;
            int gk = tk * WMMA_K + r;
            int gn = col + c;
            scalar_t v = f2h(0.0f);
            if (TransposedB) {
                if (gk < K && gn < N) v = B[gn * K + gk];
            } else {
                if (gk < K && gn < N) v = B[gk * N + gn];
            }
            Bs[idx] = v;
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, scalar_t, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, scalar_t, wmma::row_major> b_frag;

        wmma::load_matrix_sync(a_frag, As, WMMA_K);
        wmma::load_matrix_sync(b_frag, Bs, WMMA_N);
        wmma::mma_sync(acc, a_frag, b_frag, acc);

        __syncthreads();
    }

    wmma::store_matrix_sync(Cs, acc, WMMA_N, wmma::mem_row_major);
    for (int idx = lane; idx < WMMA_M * WMMA_N; idx += blockDim.x) {
        int r = idx / WMMA_N;
        int c = idx % WMMA_N;
        int gr = row + r;
        int gc = col + c;
        if (gr < M && gc < N) {
            C[gr * N + gc] = Cs[idx];
        }
    }
}

template<bool TransposedB>
__global__ void wmma_grouped_kernel(const scalar_t* A_packed,
                                    scalar_t** B_ptrs,
                                    scalar_t* C_packed,
                                    const int* expert_offsets,
                                    const int* expert_counts,
                                    int K, int N) {
    int expert = blockIdx.z;
    int M_e = expert_counts[expert];
    if (M_e <= 0) return;
    int tile_m = blockIdx.y;
    if (tile_m * WMMA_M >= M_e) return;
    int tile_n = blockIdx.x;

    const scalar_t* A = A_packed + static_cast<size_t>(expert_offsets[expert]) * K;
    const scalar_t* B = B_ptrs[expert];
    scalar_t* C = C_packed + static_cast<size_t>(expert_offsets[expert]) * N;

    int row = tile_m * WMMA_M;
    int col = tile_n * WMMA_N;

    __shared__ scalar_t As[WMMA_M * WMMA_K];
    __shared__ scalar_t Bs[WMMA_K * WMMA_N];
    __shared__ float Cs[WMMA_M * WMMA_N];

    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    int lane = threadIdx.x;
    int tile_k_count = (K + WMMA_K - 1) / WMMA_K;

    for (int tk = 0; tk < tile_k_count; ++tk) {
        for (int idx = lane; idx < WMMA_M * WMMA_K; idx += blockDim.x) {
            int r = idx / WMMA_K;
            int c = idx % WMMA_K;
            int gr = row + r;
            int gc = tk * WMMA_K + c;
            As[idx] = (gr < M_e && gc < K) ? A[gr * K + gc] : f2h(0.0f);
        }
        for (int idx = lane; idx < WMMA_K * WMMA_N; idx += blockDim.x) {
            int r = idx / WMMA_N;
            int c = idx % WMMA_N;
            int gk = tk * WMMA_K + r;
            int gn = col + c;
            scalar_t v = f2h(0.0f);
            if (TransposedB) {
                if (gk < K && gn < N) v = B[gn * K + gk];
            } else {
                if (gk < K && gn < N) v = B[gk * N + gn];
            }
            Bs[idx] = v;
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, scalar_t, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, scalar_t, wmma::row_major> b_frag;

        wmma::load_matrix_sync(a_frag, As, WMMA_K);
        wmma::load_matrix_sync(b_frag, Bs, WMMA_N);
        wmma::mma_sync(acc, a_frag, b_frag, acc);

        __syncthreads();
    }

    wmma::store_matrix_sync(Cs, acc, WMMA_N, wmma::mem_row_major);
    for (int idx = lane; idx < WMMA_M * WMMA_N; idx += blockDim.x) {
        int r = idx / WMMA_N;
        int c = idx % WMMA_N;
        int gr = row + r;
        int gc = col + c;
        if (gr < M_e && gc < N) {
            C[gr * N + gc] = f2h(Cs[idx]);
        }
    }
}

} // namespace

namespace tensor_ops {

void matmul(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream) {
    size_t m = a.size(0);
    size_t k = a.size(1);
    size_t n = b.size(1);

    dim3 blockDim(32);
    dim3 gridDim((n + WMMA_N - 1) / WMMA_N, (m + WMMA_M - 1) / WMMA_M);
    
    CHECK_CUDA(cudaSetDevice(a.device_id()));
    wmma_gemm_kernel<false><<<gridDim, blockDim, 0, stream>>>(
        a.data(), b.data(), c.data(), (int)m, (int)n, (int)k);
    CHECK_CUDA(cudaGetLastError());
}

void matmul_transposed(const Tensor& a, const Tensor& b, Tensor& c, cudaStream_t stream) {
    size_t m = a.size(0);
    size_t k = a.size(1);
    size_t n = b.size(0);

    dim3 blockDim(32);
    dim3 gridDim((n + WMMA_N - 1) / WMMA_N, (m + WMMA_M - 1) / WMMA_M);

    CHECK_CUDA(cudaSetDevice(a.device_id()));
    wmma_gemm_kernel<true><<<gridDim, blockDim, 0, stream>>>(
        a.data(), b.data(), c.data(), (int)m, (int)n, (int)k);
    CHECK_CUDA(cudaGetLastError());
}

void matmul_transposed_fp32_out(const Tensor& a, const Tensor& b, float* c, cudaStream_t stream) {
    size_t m = a.size(0);
    size_t k = a.size(1);
    size_t n = b.size(0);

    dim3 blockDim(32);
    dim3 gridDim((n + WMMA_N - 1) / WMMA_N, (m + WMMA_M - 1) / WMMA_M);

    CHECK_CUDA(cudaSetDevice(a.device_id()));
    wmma_gemm_kernel_fp32_out<true><<<gridDim, blockDim, 0, stream>>>(
        a.data(), b.data(), c, (int)m, (int)n, (int)k);
    CHECK_CUDA(cudaGetLastError());
}

void moe_grouped_matmul_transposed(const scalar_t* A_packed,
                                   scalar_t** B_ptrs,
                                   scalar_t* C_packed,
                                   const int* expert_offsets,
                                   const int* expert_counts,
                                   int topk_total,
                                   int K,
                                   int N,
                                   cudaStream_t stream) {
    if (topk_total <= 0 || K <= 0 || N <= 0) return;

    dim3 blockDim(32);
    dim3 gridDim((N + WMMA_N - 1) / WMMA_N,
                 (topk_total + WMMA_M - 1) / WMMA_M,
                 NUM_EXPERTS);

    wmma_grouped_kernel<true><<<gridDim, blockDim, 0, stream>>>(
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

void softmax(const float* x, float* y, size_t outer_size, int inner_size, cudaStream_t stream) {
    dim3 blocks(static_cast<unsigned int>(outer_size));
    dim3 threads(static_cast<unsigned int>(std::min(inner_size, 256)));
    size_t shmem = threads.x * 2 * sizeof(float);
    softmax_kernel<<<blocks, threads, shmem, stream>>>(x, y, inner_size);
    CHECK_CUDA(cudaGetLastError());
}

// Normalization
void rms_norm(const Tensor& x, const float* weight, float eps, Tensor& y, cudaStream_t stream) {
    size_t outer_size = 1;
    for (size_t i = 0; i < x.ndim() - 1; i++) {
        outer_size *= x.size(i);
    }
    size_t hidden_size = x.size(-1);
    dim3 blocks(outer_size);
    dim3 threads(std::min<size_t>(hidden_size, 256));
    size_t shmem = threads.x * sizeof(float);
    CHECK_CUDA(cudaSetDevice(x.device_id()));
    rms_norm_kernel<<<blocks, threads, shmem, stream>>>(x.data(), weight, y.data(),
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
        CHECK_CUDA(cudaMemcpyAsync(y.data(), x.data(), x.size() * sizeof(scalar_t),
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
    const scalar_t* bias_ptr = (bias && bias->size() > 0) ? bias->data() : nullptr;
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
    weight_fp32_ = load_tensor_fp32_device(weight_file, device_id_);
}

RMSNorm::~RMSNorm() {
    CHECK_CUDA(cudaSetDevice(device_id_));
    if (weight_fp32_) CHECK_CUDA(cudaFree(weight_fp32_));
}

void RMSNorm::forward(const Tensor& x, Tensor& y, cudaStream_t stream) {
    CHECK_CUDA(cudaSetDevice(device_id_));
    tensor_ops::rms_norm(x, weight_fp32_, RMS_NORM_EPS, y, stream);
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
    size_t bytes = seq_len * HEAD_DIM * sizeof(scalar_t);
    CHECK_CUDA(cudaMemcpyAsync(cos.data(), cos_cached_.data(), bytes, cudaMemcpyDeviceToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(sin.data(), sin_cached_.data(), bytes, cudaMemcpyDeviceToDevice, stream));
}
