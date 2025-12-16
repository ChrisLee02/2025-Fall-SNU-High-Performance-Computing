cpu baseline
Elapsed time: 12.322249 (sec)
Throughput: 0.081154 (samples/sec)

Cuda 포팅 (n=16)
Elapsed time: 34.179379 (sec)
Throughput: 0.468119 (samples/sec)

4개 노드 DP (n=128) 
Elapsed time: 18.147357 (sec)
Throughput: 7.053369 (samples/sec)

30 -> 메모리 고정할당 & PP

140 -> MoE 블록을 grouped sgemm으로 최적화

667, 782 -> microbatch 및 batch 크기를 키움

782 -> 820, 963, 1084 -> sgemm 최적화