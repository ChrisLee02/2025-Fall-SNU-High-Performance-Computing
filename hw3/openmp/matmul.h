#pragma once

void matmul(const float* A, const float* B, float* C, int M, int N, int K,
            int BM, int BN, int BK, int num_threads);
