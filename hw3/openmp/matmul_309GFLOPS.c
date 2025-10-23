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
  // transpose B to B_T
  float* B_T = (float*)aligned_alloc(64, sizeof(float) * K * N);
  const int BTILE = 64;

#pragma omp parallel for collapse(2) num_threads(num_threads) schedule(static)
  for (int ii = 0; ii < K; ii += BTILE) {
    for (int jj = 0; jj < N; jj += BTILE) {
      int i_end = min(ii + BTILE, K);
      int j_end = min(jj + BTILE, N);
      for (int i = ii; i < i_end; i++) {
        for (int j = jj; j < j_end; j++) {
          B_T[j * K + i] = B[i * N + j];
        }
      }
    }
  }

  int BM, BN, BK;
  BM = BN = BK = 128;

  int num_M_blocks = (M + BM - 1) / BM;
  int num_N_blocks = (N + BN - 1) / BN;

#pragma omp parallel for collapse(2) num_threads(num_threads) schedule(dynamic)
  for (int bi = 0; bi < num_M_blocks; bi++) {
    for (int bj = 0; bj < num_N_blocks; bj++) {
      int ii = bi * BM;
      int jj = bj * BN;

      int i_end = min(ii + BM, M);
      int j_end = min(jj + BN, N);

      for (int kk = 0; kk < K; kk += BK) {
        int k_end = min(kk + BK, K);

        for (int i = ii; i < i_end; i++) {
          for (int j = jj; j < j_end; j++) {
            float sum = 0.0f;
#pragma omp simd reduction(+ : sum)
            for (int k = kk; k < k_end; k++) {
              sum += A[i * K + k] * B_T[j * K + k];
            }
            C[i * N + j] += sum;
          }
        }
      }
    }
  }
  free(B_T);
}
