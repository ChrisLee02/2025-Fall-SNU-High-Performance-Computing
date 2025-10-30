#define TILE 32
#define THREAD_TILE 2

__kernel void sgemm(__global float *A, __global float *B, __global float *C,
                    int M, int N, int K) {
  // ---- ID 계산 ----
  int local_row = get_local_id(1); // 0 ~ 15
  int local_col = get_local_id(0); // 0 ~ 15
  int group_row = get_group_id(1);
  int group_col = get_group_id(0);

  // 각 스레드가 담당하는 2x2 output block의 시작점
  int global_row = group_row * TILE + local_row * THREAD_TILE;
  int global_col = group_col * TILE + local_col * THREAD_TILE;

  // ---- 로컬 메모리 ----
  __local float A_tile[TILE][TILE];
  __local float B_tile[TILE][TILE];

  // ---- 누적 변수 (2x2 per thread) ----
  float sum00 = 0.0f, sum01 = 0.0f;
  float sum10 = 0.0f, sum11 = 0.0f;

  // ---- 타일 루프 ----
  for (int t = 0; t < K; t += TILE) {
    // A, B 타일 로드
    for (int i = 0; i < THREAD_TILE; i++) {
      for (int j = 0; j < THREAD_TILE; j++) {
        int a_r = global_row + i;
        int a_c = t + local_col * THREAD_TILE + j;
        int b_r = t + local_row * THREAD_TILE + i;
        int b_c = global_col + j;

        if (a_r < M && a_c < K)
          A_tile[a_r - group_row * TILE][a_c - t] = A[a_r * K + a_c];
        else
          A_tile[a_r - group_row * TILE][a_c - t] = 0.0f;

        if (b_r < K && b_c < N)
          B_tile[b_r - t][b_c - group_col * TILE] = B[b_r * N + b_c];
        else
          B_tile[b_r - t][b_c - group_col * TILE] = 0.0f;
      }
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    // ---- 연산 ----
    for (int k = 0; k < TILE; k++) {
      // A fragment (2행)
      float a0 = A_tile[local_row * THREAD_TILE + 0][k];
      float a1 = A_tile[local_row * THREAD_TILE + 1][k];

      // B fragment (2열)
      float b0 = B_tile[k][local_col * THREAD_TILE + 0];
      float b1 = B_tile[k][local_col * THREAD_TILE + 1];

      // FMA 누적 (2x2)
      sum00 += a0 * b0;
      sum01 += a0 * b1;
      sum10 += a1 * b0;
      sum11 += a1 * b1;
    }

    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // ---- 결과 쓰기 ----
  int r0 = global_row + 0;
  int r1 = global_row + 1;
  int c0 = global_col + 0;
  int c1 = global_col + 1;

  if (r0 < M && c0 < N)
    C[r0 * N + c0] = sum00;
  if (r0 < M && c1 < N)
    C[r0 * N + c1] = sum01;
  if (r1 < M && c0 < N)
    C[r1 * N + c0] = sum10;
  if (r1 < M && c1 < N)
    C[r1 * N + c1] = sum11;
}

__kernel void sgemm_naive(__global float *A, __global float *B,
                          __global float *C, int M, int N, int K) {
  int row = get_global_id(1);
  int col = get_global_id(0);

  if (row < M && col < N) {
    float sum = 0.0f;
    for (int k = 0; k < K; k++) {
      sum += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
  }
}
