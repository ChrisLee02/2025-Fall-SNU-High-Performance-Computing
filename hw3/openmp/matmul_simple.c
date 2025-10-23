#define _GNU_SOURCE
#include "util.h"
#include <immintrin.h>
#include <omp.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

void matmul(float* A, float* B, float* C, int M, int N, int K,
            int num_threads) {
// TODO : FILL IN HERE

// with ikj loop order, parellelize outermost i loop with OpenMP
#pragma omp parallel for num_threads(num_threads)
  for (int i = 0; i < M; i++) {
    for (int k = 0; k < K; k++) {
      float a_val = A[i * K + k];
      for (int j = 0; j < N; j++) {
        C[i * N + j] += a_val * B[k * N + j];
      }
    }
  }
}
