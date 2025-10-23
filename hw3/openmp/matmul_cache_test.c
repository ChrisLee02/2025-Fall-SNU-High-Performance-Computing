#define _GNU_SOURCE
#include "util.h"
#include <immintrin.h>
#include <omp.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

static inline int min(int a, int b) { return (a < b) ? a : b; }

void matmul(float* A, float* B, float* C, int M, int N, int K,
            int num_threads) {
  int BM = 128;
  int BN = 128;
  int BK = 128;

  printf("BM=%d, BN=%d, BK=%d\n", BM, BN, BK);

#pragma omp parallel for num_threads(num_threads) schedule(static)
  for (int ii = 0; ii < M; ii += BM) {
    for (int jj = 0; jj < N; jj += BN) {
      for (int kk = 0; kk < K; kk += BK) {
        int i_end = min(ii + BM, M);
        int j_end = min(jj + BN, N);
        int k_end = min(kk + BK, K);
        for (int i = ii; i < i_end; i++) {
          for (int k = kk; k < k_end; k++) {
            float a_val = A[i * K + k];
            for (int j = jj; j < j_end; j++) {
              C[i * N + j] += a_val * B[k * N + j];
            }
          }
        }
      }
    }
  }
}
