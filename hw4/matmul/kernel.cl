#define TILE 32

__kernel void sgemm(__global float *A, __global float *B, __global float *C,
                    int M, int N, int K) {
  int global_row = get_global_id(1);
  int global_col = get_global_id(0);
  int local_row = get_local_id(1);
  int local_col = get_local_id(0);
  __local float A_tile[TILE][TILE];
  __local float B_tile[TILE][TILE];
  float sum = 0.0f;

  for (int t = 0; t < K; t += TILE) {
    int a_row = global_row;
    int a_col = t + local_col;
    int b_row = t + local_row;
    int b_col = global_col;

    if (a_row < M && a_col < K)
      A_tile[local_row][local_col] = A[a_row * K + a_col];
    else
      A_tile[local_row][local_col] = 0.0f;

    if (b_row < K && b_col < N)
      B_tile[local_row][local_col] = B[b_row * N + b_col];
    else
      B_tile[local_row][local_col] = 0.0f;

    barrier(CLK_LOCAL_MEM_FENCE);

#pragma unroll
    for (int k = 0; k < TILE; k++) {
      sum += A_tile[local_row][k] * B_tile[k][local_col];
    }

    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (global_row < M && global_col < N)
    C[global_row * N + global_col] = sum;
}
