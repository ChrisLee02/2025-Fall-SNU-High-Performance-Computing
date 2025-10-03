#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <immintrin.h>

struct thread_arg {
  const float *A;
  const float *B_T;
  float *C;
  int M;
  int N;
  int K;
  int num_threads;
  int rank; /* id of this thread */
} args[256];
static pthread_t threads[256];

static inline int min(int a, int b) { return (a < b) ? a : b; }

static void *matmul_kernel(void *arg) {
  struct thread_arg *input = (struct thread_arg *)arg;
  const float *A = (*input).A;
  const float *B_T = (*input).B_T;
  float *C = (*input).C;
  int M = (*input).M;
  int N = (*input).N;
  int K = (*input).K;
  int num_threads = (*input).num_threads;
  int rank = (*input).rank;

  // todo: Fill here
  int BM, BN, BK;
  BM = BN = BK = 64;

  int num_M_blocks = (M + BM - 1) / BM;
  int num_N_blocks = (N + BN - 1) / BN;

  int total_blocks = num_M_blocks * num_N_blocks;
  int blocks_per_thread = (total_blocks + num_threads - 1) / num_threads;
  int start_block = rank * blocks_per_thread;
  int end_block = min(start_block + blocks_per_thread, total_blocks);

  for (int b = start_block; b < end_block; b++) {
    int bi = b / num_N_blocks;
    int bj = b % num_N_blocks;
    int ii = bi * BM;
    int jj = bj * BN;

    int i_end = min(ii + BM, M);
    int j_end = min(jj + BN, N);

    for (int i = ii; i < i_end; i++) {
      for (int j = jj; j < j_end; j++) {
        float sum = 0.0f;
        for (int kk = 0; kk < K; kk++) {
          sum += A[i * K + kk] * B_T[j * K + kk];
        }
        C[i * N + j] = sum;
      }
    }
  }

  return NULL;
}

// M x K, K x N -> M x N
void matmul(const float *A, const float *B, float *C, int M, int N, int K,
            int num_threads) {
  if (num_threads > 256) {
    fprintf(stderr, "num_threads must be <= 256\n");
    exit(EXIT_FAILURE);
  }

  float *B_T = (float *)malloc(sizeof(float) * N * K);
  if (B_T == NULL) {
    fprintf(stderr, "malloc failed\n");
    exit(EXIT_FAILURE);
  }

  for (int i = 0; i < N; i++) {
    for (int j = 0; j < K; j++) {
      B_T[i * K + j] = B[j * N + i];
    }
  }

  int err;
  for (int t = 0; t < num_threads; ++t) {
    args[t].A = A, args[t].B_T = B_T, args[t].C = C, args[t].M = M,
    args[t].N = N, args[t].K = K, args[t].num_threads = num_threads,
    args[t].rank = t;
    err = pthread_create(&threads[t], NULL, matmul_kernel, (void *)&args[t]);
    if (err) {
      printf("pthread_create(%d) failed with err %d\n", t, err);
      free(B_T);
      exit(EXIT_FAILURE);
    }
  }

  for (int t = 0; t < num_threads; ++t) {
    err = pthread_join(threads[t], NULL);
    if (err) {
      printf("pthread_join(%d) failed with err %d\n", t, err);
      free(B_T);
      exit(EXIT_FAILURE);
    }
  }
  free(B_T);
}
