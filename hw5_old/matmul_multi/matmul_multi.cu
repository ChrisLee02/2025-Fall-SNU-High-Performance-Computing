#include "matmul_multi.h"
#include "util.h"

#include <stdio.h>
#include <cuda_runtime.h>

#define CUDA_CALL(f)                                                           \
  {                                                                            \
    cudaError_t err = (f);                                                     \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error at [%s:%d] %d %s\n", __FILE__, __LINE__,     \
              err, cudaGetErrorString(err));                                   \
      exit(1);                                                                 \
    }                                                                          \
  }

#define MAX_NUM_GPU 4
#define TILE_SIZE 32
#define MICRO_TILE_N 8
#define MICRO_TILE_M 2
#define THREADS_PER_BLOCK_X (TILE_SIZE / MICRO_TILE_N)
#define THREADS_PER_BLOCK_Y (TILE_SIZE / MICRO_TILE_M)

#if (TILE_SIZE % MICRO_TILE_N) != 0
#error "TILE_SIZE must be divisible by MICRO_TILE_N"
#endif

#if (TILE_SIZE % MICRO_TILE_M) != 0
#error "TILE_SIZE must be divisible by MICRO_TILE_M"
#endif

static int num_devices = 0;
static cudaStream_t streams[MAX_NUM_GPU];
static bool full_peer_access = false;

__global__ void matmul_kernel(const float *__restrict__ A,
                              const float *__restrict__ B,
                              float *__restrict__ C, int Mlocal, int N, int K) {
  __shared__ float As[TILE_SIZE][TILE_SIZE + 1];
  __shared__ float Bs[TILE_SIZE][TILE_SIZE + 1];

  const int blockRow = blockIdx.y * TILE_SIZE;
  const int blockCol = blockIdx.x * TILE_SIZE;
  const int rowOffset = threadIdx.y * MICRO_TILE_M;
  const int colOffset = threadIdx.x * MICRO_TILE_N;
  const int rowBase = blockRow + rowOffset;
  const int colBase = blockCol + colOffset;

  float accum[MICRO_TILE_M][MICRO_TILE_N];
#pragma unroll
  for (int mi = 0; mi < MICRO_TILE_M; ++mi) {
#pragma unroll
    for (int ni = 0; ni < MICRO_TILE_N; ++ni) {
      accum[mi][ni] = 0.0f;
    }
  }

  const int numTiles = (K + TILE_SIZE - 1) / TILE_SIZE;
  for (int tileIdx = 0; tileIdx < numTiles; ++tileIdx) {
    const int tiledColA = tileIdx * TILE_SIZE;
    const int tiledRowB = tileIdx * TILE_SIZE;

    for (int vec = threadIdx.x; vec < TILE_SIZE / 4; vec += THREADS_PER_BLOCK_X) {
      int col = vec * 4;
      int globalColA = tiledColA + col;
      for (int mi = 0; mi < MICRO_TILE_M; ++mi) {
        int sharedRow = rowOffset + mi;
        int globalRow = rowBase + mi;
        if (globalRow < Mlocal && globalColA + 3 < K) {
          const float4 *src =
              reinterpret_cast<const float4 *>(&A[globalRow * K + globalColA]);
          float4 data = *src;
          As[sharedRow][col + 0] = data.x;
          As[sharedRow][col + 1] = data.y;
          As[sharedRow][col + 2] = data.z;
          As[sharedRow][col + 3] = data.w;
        } else {
#pragma unroll
          for (int lane = 0; lane < 4; ++lane) {
            int gcol = globalColA + lane;
            As[sharedRow][col + lane] =
                (globalRow < Mlocal && gcol < K) ? A[globalRow * K + gcol]
                                                 : 0.0f;
          }
        }
      }
    }

    for (int vec = threadIdx.x; vec < TILE_SIZE / 4; vec += THREADS_PER_BLOCK_X) {
      int col = vec * 4;
      int globalCol = blockCol + col;
      for (int mi = 0; mi < MICRO_TILE_M; ++mi) {
        int sharedRow = rowOffset + mi;
        int globalRow = tiledRowB + sharedRow;
        if (globalRow < K && globalCol + 3 < N) {
          const float4 *src =
              reinterpret_cast<const float4 *>(&B[globalRow * N + globalCol]);
          float4 data = *src;
          Bs[sharedRow][col + 0] = data.x;
          Bs[sharedRow][col + 1] = data.y;
          Bs[sharedRow][col + 2] = data.z;
          Bs[sharedRow][col + 3] = data.w;
        } else {
#pragma unroll
          for (int lane = 0; lane < 4; ++lane) {
            int gcol = globalCol + lane;
            Bs[sharedRow][col + lane] =
                (globalRow < K && gcol < N) ? B[globalRow * N + gcol] : 0.0f;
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
        bFrag[ni] = Bs[k][colOffset + ni];
      }

#pragma unroll
      for (int mi = 0; mi < MICRO_TILE_M; ++mi) {
        float aVal = As[rowOffset + mi][k];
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
    int globalRow = rowBase + mi;
    if (globalRow >= Mlocal)
      continue;
#pragma unroll
    for (int ni = 0; ni < MICRO_TILE_N; ++ni) {
      int globalCol = colBase + ni;
      if (globalCol < N) {
        C[globalRow * N + globalCol] = accum[mi][ni];
      }
    }
  }
}

// Array of device (GPU) pointers
static float *a_d[MAX_NUM_GPU];
static float *b_d[MAX_NUM_GPU];
static float *c_d[MAX_NUM_GPU];
static int Mbegin[MAX_NUM_GPU], Mend[MAX_NUM_GPU];

void matmul(const float *A, const float *B, float *C, int M, int N, int K) {

  size_t bytesA = static_cast<size_t>(M) * K * sizeof(float);
  size_t bytesB = static_cast<size_t>(K) * N * sizeof(float);
  size_t bytesC = static_cast<size_t>(M) * N * sizeof(float);

  CUDA_CALL(cudaHostRegister(const_cast<float *>(A), bytesA,
                             cudaHostRegisterDefault));
  CUDA_CALL(cudaHostRegister(const_cast<float *>(B), bytesB,
                             cudaHostRegisterDefault));
  CUDA_CALL(cudaHostRegister(C, bytesC, cudaHostRegisterDefault));

  bool use_peer_broadcast = full_peer_access && num_devices > 1;
  cudaEvent_t evtBReady;
  bool evt_created = false;

  if (use_peer_broadcast) {
    CUDA_CALL(cudaSetDevice(0));
    CUDA_CALL(cudaMemcpyAsync(b_d[0], B, bytesB, cudaMemcpyHostToDevice,
                              streams[0]));
    CUDA_CALL(cudaEventCreateWithFlags(&evtBReady, cudaEventDisableTiming));
    CUDA_CALL(cudaEventRecord(evtBReady, streams[0]));
    evt_created = true;
    for (int i = 1; i < num_devices; i++) {
      CUDA_CALL(cudaSetDevice(i));
      CUDA_CALL(cudaStreamWaitEvent(streams[i], evtBReady, 0));
      CUDA_CALL(cudaMemcpyPeerAsync(b_d[i], i, b_d[0], 0, bytesB, streams[i]));
    }
  } else {
    for (int i = 0; i < num_devices; i++) {
      CUDA_CALL(cudaSetDevice(i));
      CUDA_CALL(cudaMemcpyAsync(b_d[i], B, bytesB, cudaMemcpyHostToDevice,
                                streams[i]));
    }
  }

  // Upload slices of A matrix to every GPU
  for (int i = 0; i < num_devices; i++) {
    int rows = Mend[i] - Mbegin[i];
    size_t bytesSlice = static_cast<size_t>(rows) * K * sizeof(float);
    CUDA_CALL(cudaSetDevice(i));
    CUDA_CALL(cudaMemcpyAsync(a_d[i], A + Mbegin[i] * K, bytesSlice,
                              cudaMemcpyHostToDevice, streams[i]));
  }

  dim3 blockDim(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y, 1);

  // Launch kernel and schedule D2H copies on every GPU
  for (int i = 0; i < num_devices; i++) {
    int rows = Mend[i] - Mbegin[i];
    dim3 gridDim((N + TILE_SIZE - 1) / TILE_SIZE,
                 (rows + TILE_SIZE - 1) / TILE_SIZE, 1);

    CUDA_CALL(cudaSetDevice(i));
    matmul_kernel<<<gridDim, blockDim, 0, streams[i]>>>(a_d[i], b_d[i], c_d[i],
                                                        rows, N, K);
    size_t bytesSliceC = static_cast<size_t>(rows) * N * sizeof(float);
    CUDA_CALL(cudaMemcpyAsync(C + Mbegin[i] * N, c_d[i], bytesSliceC,
                              cudaMemcpyDeviceToHost, streams[i]));
  }

  // Wait for all queued work to finish
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i));
    CUDA_CALL(cudaStreamSynchronize(streams[i]));
  }

  if (evt_created) {
    CUDA_CALL(cudaEventDestroy(evtBReady));
  }

  // DO NOT REMOVE; NEEDED FOR TIME MEASURE
  CUDA_CALL(cudaSetDevice(0));
  CUDA_CALL(cudaDeviceSynchronize());

  CUDA_CALL(cudaHostUnregister(const_cast<float *>(A)));
  CUDA_CALL(cudaHostUnregister(const_cast<float *>(B)));
  CUDA_CALL(cudaHostUnregister(C));
}

void matmul_initialize(int M, int N, int K) {

  CUDA_CALL(cudaGetDeviceCount(&num_devices));
  if (num_devices > MAX_NUM_GPU) {
    num_devices = MAX_NUM_GPU;
  }
  if (num_devices > M) {
    num_devices = M;
  }

  if (num_devices <= 0) {
    printf("No CUDA device found. Aborting\n");
    exit(1);
  }

  printf("Using %d devices\n", num_devices);
  for (int i = 0; i < num_devices; i++) {
    cudaDeviceProp prop;
    CUDA_CALL(cudaGetDeviceProperties(&prop, i));

    // Try printing more detailed information here
    printf("GPU %d: %s\n", i, prop.name);
  }

  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i));
    CUDA_CALL(cudaStreamCreate(&streams[i]));
  }

  full_peer_access = num_devices > 1;
  if (num_devices > 1) {
    for (int i = 0; i < num_devices; i++) {
      for (int j = 0; j < num_devices; j++) {
        if (i == j)
          continue;
        int can_access = 0;
        CUDA_CALL(cudaDeviceCanAccessPeer(&can_access, i, j));
        if (!can_access) {
          full_peer_access = false;
          continue;
        }
        CUDA_CALL(cudaSetDevice(i));
        cudaError_t perr = cudaDeviceEnablePeerAccess(j, 0);
        if (perr == cudaErrorPeerAccessAlreadyEnabled) {
          cudaGetLastError();
        } else {
          CUDA_CALL(perr);
        }
      }
    }
  }

  // Setup problem size for each GPU
  for (int i = 0; i < num_devices; i++) {
    Mbegin[i] = (M / num_devices) * i;
    Mend[i] = (M / num_devices) * (i + 1);
  }
  Mend[num_devices - 1] = M;

  // Allocate device memory for each GPU
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i));
    CUDA_CALL(cudaMalloc(&a_d[i], (Mend[i] - Mbegin[i]) * K * sizeof(float)));
    CUDA_CALL(cudaMalloc(&b_d[i], K * N * sizeof(float)));
    CUDA_CALL(cudaMalloc(&c_d[i], (Mend[i] - Mbegin[i]) * N * sizeof(float)));
  }
}

void matmul_finalize() {

  // Free all GPU memory
  for (int i = 0; i < num_devices; i++) {
    CUDA_CALL(cudaSetDevice(i));
    CUDA_CALL(cudaFree(a_d[i]));
    CUDA_CALL(cudaFree(b_d[i]));
    CUDA_CALL(cudaFree(c_d[i]));
    CUDA_CALL(cudaStreamDestroy(streams[i]));
  }
}
