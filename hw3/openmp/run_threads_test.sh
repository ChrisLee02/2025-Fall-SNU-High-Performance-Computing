#!/bin/bash

M=4096
N=4096
K=4096

# 1~16 (step 2)
for t in $(seq 1 1 16)
do
  echo "Running with $t threads"
  srun --nodes=1 --exclusive numactl --physcpubind=0-63 ./main -v -t $t -n 5 $M $N $K
done

# 16~64 (step 8)
for t in $(seq 16 8 64)
do
  echo "Running with $t threads"
  srun --nodes=1 --exclusive numactl --physcpubind=0-63 ./main -v -t $t -n 5 $M $N $K
done

# 64~128 (step 16)
for t in $(seq 64 16 128)
do
  echo "Running with $t threads"
  srun --nodes=1 --exclusive numactl --physcpubind=0-63 ./main -v -t $t -n 5 $M $N $K
done

# 128~256 (step 32)
for t in $(seq 128 32 256)
do
  echo "Running with $t threads"
  srun --nodes=1 --exclusive numactl --physcpubind=0-63 ./main -v -t $t -n 5 $M $N $K
done
