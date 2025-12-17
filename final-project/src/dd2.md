#define TILE_M 64
#define TILE_N 128
#define TILE_K 16
#define THREAD_M 8
#define THREAD_N 4

Elapsed time: 0.883165 (sec)
Throughput: 1159.465763 (samples/sec)

#define TILE_M 64
#define TILE_N 128
#define TILE_K 16
#define THREAD_M 8
#define THREAD_N 8
INVALID

#define TILE_M 64
#define TILE_N 128
#define TILE_K 16
#define THREAD_M 8
#define THREAD_N 4
with no padding
Elapsed time: 0.955263 (sec)
Throughput: 1071.956280 (samples/sec)

#define TILE_M 64
#define TILE_N 128
#define TILE_K 32
#define THREAD_M 8
#define THREAD_N 4
shared mem over