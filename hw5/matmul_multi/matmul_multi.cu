#include "matmul_multi.h"
#include "util.h"

#include <stdio.h>
#include <cuda_runtime.h>

#define CUDA_CALL(f)                                                       \
  {                                                                        \
    cudaError_t err = (f);                                                 \
    if (err != cudaSuccess) {                                              \
      fprintf(stderr, "CUDA error at [%s:%d] %d %s\n", __FILE__, __LINE__, \
              err, cudaGetErrorString(err));                               \
      exit(1);                                                             \
    }                                                                      \
  }

#define MAX_NUM_GPU 4
int num_devices = 0;

#define TILE_SIZE 32
#define MICRO_TILE_M 4
#define MICRO_TILE_N 8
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

// Array of device (GPU) pointers
static float* a_d[MAX_NUM_GPU];
static float* b_d[MAX_NUM_GPU];
static float* c_d[MAX_NUM_GPU];
static int Mbegin[MAX_NUM_GPU], Mend[MAX_NUM_GPU];

// GPU당 stream (비동기 복사 + 커널 실행용)
static cudaStream_t streams[MAX_NUM_GPU];

// 호스트 쪽 A/B 포인터 캐싱
static const float* cached_A_ptr = NULL;
static int cached_A_M = 0;
static int cached_A_K = 0;

static const float* cached_B_ptr = NULL;
static int cached_B_K = 0;
static int cached_B_N = 0;

void matmul(const float* A, const float* B, float* C, int M, int N, int K) {
  // A, B를 이전 호출과 비교해서 업로드 필요 여부 결정
  int need_upload_A =
      (cached_A_ptr != A) || (cached_A_M != M) || (cached_A_K != K);
  int need_upload_B =
      (cached_B_ptr != B) || (cached_B_K != K) || (cached_B_N != N);

  dim3 blockDim(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y, 1);
  const int gridDimX = (N + TILE_SIZE - 1) / TILE_SIZE;

  // 각 GPU에 대해:
  // 1) (필요시) A 부분 행렬 비동기 복사 (H2D)
  // 2) (필요시) B 전체 비동기 복사 (H2D)
  // 3) 커널 런치
  // 4) C의 부분 행렬 비동기 복사 (D2H)
  for (int i = 0; i < num_devices; i++) {
    int subM = Mend[i] - Mbegin[i];
    int rowOffset = Mbegin[i];

    if (subM <= 0) continue;

    dim3 gridDim(gridDimX, (subM + TILE_SIZE - 1) / TILE_SIZE, 1);

    CUDA_CALL(cudaSetDevice(i));

    // 1) A 부분 행렬 복사 (Host -> Device), 첫 호출일 때만
    if (need_upload_A) {
      CUDA_CALL(cudaMemcpyAsync(a_d[i], A + (size_t)rowOffset * K,
                                (size_t)subM * K * sizeof(float),
                                cudaMemcpyHostToDevice, streams[i]));
    }

    // 2) B 전체 복사 (Host -> Device), 첫 호출일 때만
    if (need_upload_B) {
      CUDA_CALL(cudaMemcpyAsync(b_d[i], B, (size_t)K * N * sizeof(float),
                                cudaMemcpyHostToDevice, streams[i]));
    }

    // 3) 커널 런치 (동일 stream에 넣어서 copy 이후 실행되도록 보장)
    matmul_kernel<<<gridDim, blockDim, 0, streams[i]>>>(a_d[i], b_d[i], c_d[i],
                                                        subM, N, K);
    CUDA_CALL(cudaGetLastError());

    // 4) C 부분 행렬 복사 (Device -> Host), 매 호출마다 필요
    CUDA_CALL(cudaMemcpyAsync(C + (size_t)rowOffset * N, c_d[i],
                              (size_t)subM * N * sizeof(float),
                              cudaMemcpyDeviceToHost, streams[i]));
  }

  // 업로드를 한 번이라도 했다면 캐시 갱신
  if (need_upload_A) {
    cached_A_ptr = A;
    cached_A_M = M;
    cached_A_K = K;
  }
  if (need_upload_B) {
    cached_B_ptr = B;
    cached_B_K = K;
    cached_B_N = N;
  }

  // 모든 GPU의 stream 작업이 끝날 때까지 대기
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i));
    CUDA_CALL(cudaStreamSynchronize(streams[i]));
  }

  // DO NOT REMOVE; NEEDED FOR TIME MEASURE
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i));
    CUDA_CALL(cudaDeviceSynchronize());
  }
}

void matmul_initialize(int M, int N, int K) {
  CUDA_CALL(cudaGetDeviceCount(&num_devices));

  if (num_devices > MAX_NUM_GPU) {
    num_devices = MAX_NUM_GPU;
  }

  printf("Using %d devices\n", num_devices);
  for (int i = 0; i < num_devices; i++) {
    cudaDeviceProp prop;
    CUDA_CALL(cudaGetDeviceProperties(&prop, i));

    // Try printing more detailed information here
    printf("GPU %d: %s\n", i, prop.name);
  }

  if (num_devices <= 0) {
    printf("No CUDA device found. Aborting\n");
    exit(1);
  }

  // Setup problem size for each GPU (M dimension partitioning)
  for (int i = 0; i < num_devices; i++) {
    Mbegin[i] = (M / num_devices) * i;
    Mend[i] = (M / num_devices) * (i + 1);
  }
  Mend[num_devices - 1] = M;

  // Allocate device memory and create streams for each GPU
  for (int i = 0; i < num_devices; i++) {
    int subM = Mend[i] - Mbegin[i];

    CUDA_CALL(cudaSetDevice(i));
    if (subM > 0) {
      CUDA_CALL(cudaMalloc(&a_d[i], (size_t)subM * K * sizeof(float)));
      CUDA_CALL(cudaMalloc(&b_d[i], (size_t)K * N * sizeof(float)));
      CUDA_CALL(cudaMalloc(&c_d[i], (size_t)subM * N * sizeof(float)));
    } else {
      a_d[i] = NULL;
      b_d[i] = NULL;
      c_d[i] = NULL;
    }

    CUDA_CALL(cudaStreamCreate(&streams[i]));
  }

  // A/B 캐시 초기화
  cached_A_ptr = NULL;
  cached_A_M = 0;
  cached_A_K = 0;

  cached_B_ptr = NULL;
  cached_B_K = 0;
  cached_B_N = 0;
}

void matmul_finalize() {
  // Free all GPU memory and destroy streams
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i));

    if (a_d[i]) CUDA_CALL(cudaFree(a_d[i]));
    if (b_d[i]) CUDA_CALL(cudaFree(b_d[i]));
    if (c_d[i]) CUDA_CALL(cudaFree(c_d[i]));

    CUDA_CALL(cudaStreamDestroy(streams[i]));
  }
}
