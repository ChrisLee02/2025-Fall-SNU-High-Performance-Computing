#define TILE_M 64
#define TILE_N 64
#define TILE_K 8
#define THREAD_M 8
#define THREAD_N 4

Elapsed time: 1.063217 (sec)
Throughput: 963.115197 (samples/sec)

#define TILE_M 64
#define TILE_N 128
#define TILE_K 16
#define THREAD_M 8
#define THREAD_N 4
Elapsed time: 0.944337 (sec)
Throughput: 1084.359222 (samples/sec)

#define TILE_M 64
#define TILE_N 128
#define TILE_K 32
#define THREAD_M 8
#define THREAD_N 2
Elapsed time: 1.303654 (sec)
Throughput: 785.484387 (samples/sec)

#define TILE_M 64
#define TILE_N 64
#define TILE_K 16
#define THREAD_M 4
#define THREAD_N 4
Elapsed time: 1.212766 (sec)
Throughput: 844.350847 (samples/sec)

#define TILE_M 128
#define TILE_N 128
#define TILE_K 16
#define THREAD_M 8
#define THREAD_N 8
Elapsed time: 1.256287 (sec)
Throughput: 815.100079 (samples/sec)

#define TILE_M 64
#define TILE_N 128
#define TILE_K 16
#define THREAD_M 8
#define THREAD_N 8  // 기존 4 -> 8로 변경
Elapsed time: 1.061603 (sec)
Throughput: 964.579106 (samples/sec)

#define TILE_M 128
#define TILE_N 64
#define TILE_K 16
#define THREAD_M 8
#define THREAD_N 4
Elapsed time: 1.173649 (sec)
Throughput: 872.492409 (samples/sec)

#define TILE_M 64
#define TILE_N 128
#define TILE_K 16
#define THREAD_M 4  // 기존 8 -> 4
#define THREAD_N 8  // 기존 4 -> 8
Elapsed time: 1.520885 (sec)
Throughput: 673.292253 (samples/sec)

#define TILE_M 128
#define TILE_N 128
#define TILE_K 8    // 16 -> 8로 줄여서 부담 완화
#define THREAD_M 8
#define THREAD_N 8
Elapsed time: 1.243254 (sec)
Throughput: 823.644822 (samples/sec)

#define TILE_M 64
#define TILE_N 64
#define TILE_K 16
#define THREAD_M 8
#define THREAD_N 8
Elapsed time: 1.165518 (sec)
Throughput: 878.579079 (samples/sec)
