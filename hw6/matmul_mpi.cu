#include "matmul.h"
#include "util.h"

#include <cuda_runtime.h>
#include <mpi.h>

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

static int mpi_rank = 0;
static int mpi_size = 1;

#define MAX_NUM_GPU 4
#define MAX_NUM_NODE 4
int num_devices = 0;

// local rows assigned to this rank
static int M_local = 0;
static int row_begin = 0;

// Array of device (GPU) pointers
static float* a_d[MAX_NUM_GPU];
static float* b_d[MAX_NUM_GPU];
static float* c_d[MAX_NUM_GPU];

// M dimension partitioning info
static int Mbegin[MAX_NUM_GPU], Mend[MAX_NUM_GPU];

// GPU당 stream (비동기 복사 + 커널 실행용)
static cudaStream_t h2d_streams[MAX_NUM_GPU];
static cudaStream_t kernel_streams[MAX_NUM_GPU];
static cudaStream_t d2h_streams[MAX_NUM_GPU];

void matmul(const float* A, const float* B, float* C, int M, int N, int K) {
  float* A_local = (float*)(A + (size_t)row_begin * K);
  float* C_local = (float*)(C + (size_t)row_begin * N);

  int sendcounts[MAX_NUM_NODE];  // # of data to send to each rank
  int displs[MAX_NUM_NODE];      // offset for each rank

  if (mpi_rank == 0) {
    int base = M / mpi_size;
    int rem = M % mpi_size;

    int offset = 0;
    for (int r = 0; r < mpi_size; r++) {
      // basically M / mpi_size is allocated,
      // last one gets the remaining rows additionally
      int rows = base + (r == mpi_size - 1 ? rem : 0);
      sendcounts[r] = rows * K;
      displs[r] = offset * K;
      offset += rows;
    }
  }

  // Scatter A matrix rows to all ranks from rank 0
  MPI_Scatterv(A, sendcounts, displs, MPI_FLOAT, A_local, M_local * K,
               MPI_FLOAT, 0, MPI_COMM_WORLD);

  // Broadcast B matrix to all ranks from rank 0
  MPI_Bcast((void*)B, K * N, MPI_FLOAT, 0, MPI_COMM_WORLD);

  for (int i = 0; i < num_devices; i++) {
    cudaSetDevice(i);

    int rows = Mend[i] - Mbegin[i];
    const float* A_sub = A_local + (size_t)Mbegin[i] * K;

    cudaMemcpyAsync(a_d[i], A_sub, rows * K * sizeof(float),
                    cudaMemcpyHostToDevice, h2d_streams[i]);

    cudaMemcpyAsync(b_d[i], B, (size_t)K * N * sizeof(float),
                    cudaMemcpyHostToDevice, h2d_streams[i]);
  }

  for (int i = 0; i < num_devices; i++) {
    cudaSetDevice(i);

    dim3 blockDim(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y, 1);
    dim3 gridDim((N + TILE_SIZE - 1) / TILE_SIZE,
                 ((Mend[i] - Mbegin[i]) + TILE_SIZE - 1) / TILE_SIZE, 1);

    matmul_kernel<<<gridDim, blockDim, 0, kernel_streams[i]>>>(
        a_d[i], b_d[i], c_d[i], Mend[i] - Mbegin[i], N, K);
  }

  for (int i = 0; i < num_devices; i++) {
    cudaSetDevice(i);
    int rows = Mend[i] - Mbegin[i];
    float* C_sub = C_local + (size_t)Mbegin[i] * N;

    cudaMemcpyAsync(C_sub, c_d[i], rows * N * sizeof(float),
                    cudaMemcpyDeviceToHost, d2h_streams[i]);
  }

  for (int i = 0; i < num_devices; i++) {
    cudaSetDevice(i);
    cudaStreamSynchronize(d2h_streams[i]);
  }

  int recvcounts[MAX_NUM_NODE];
  int rdispls[MAX_NUM_NODE];

  if (mpi_rank == 0) {
    int base = M / mpi_size;
    int rem = M % mpi_size;

    int offset = 0;
    for (int r = 0; r < mpi_size; r++) {
      int rows = base + (r == mpi_size - 1 ? rem : 0);
      recvcounts[r] = rows * N;  // GATHER uses N
      rdispls[r] = offset * N;
      offset += rows;
    }
  }

  MPI_Gatherv(C_local, M_local * N, MPI_FLOAT, C, recvcounts, rdispls,
              MPI_FLOAT, 0, MPI_COMM_WORLD);
}

void matmul_initialize(int M, int N, int K) {
  MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

  int row_per_rank = M / mpi_size;
  row_begin = mpi_rank * row_per_rank;
  int row_end = (mpi_rank == mpi_size - 1) ? M : row_begin + row_per_rank;

  M_local = row_end - row_begin;

  cudaGetDeviceCount(&num_devices);

  if (num_devices <= 0) {
    exit(1);
  }

  // Setup problem size for each GPU (M dimension partitioning)
  for (int i = 0; i < num_devices; i++) {
    Mbegin[i] = (M_local / num_devices) * i;
    Mend[i] = (M_local / num_devices) * (i + 1);
  }
  Mend[num_devices - 1] = M_local;

  // Allocate device memory and create streams for each GPU
  for (int i = 0; i < num_devices; i++) {
    cudaSetDevice(i);
    cudaMalloc(&a_d[i], (Mend[i] - Mbegin[i]) * K * sizeof(float));
    cudaMalloc(&b_d[i], K * N * sizeof(float));
    cudaMalloc(&c_d[i], (Mend[i] - Mbegin[i]) * N * sizeof(float));

    cudaStreamCreate(&h2d_streams[i]);
    cudaStreamCreate(&kernel_streams[i]);
    cudaStreamCreate(&d2h_streams[i]);
  }
}

void matmul_finalize() {
  for (int i = 0; i < num_devices; i++) {
    cudaSetDevice(i);

    if (a_d[i]) cudaFree(a_d[i]);
    if (b_d[i]) cudaFree(b_d[i]);
    if (c_d[i]) cudaFree(c_d[i]);

    if (h2d_streams[i]) cudaStreamDestroy(h2d_streams[i]);
    if (kernel_streams[i]) cudaStreamDestroy(kernel_streams[i]);
    if (d2h_streams[i]) cudaStreamDestroy(d2h_streams[i]);
  }
}