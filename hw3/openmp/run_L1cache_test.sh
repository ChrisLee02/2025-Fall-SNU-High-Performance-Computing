#!/bin/bash

# for i in {1..64}; do
#     bk=$((i * 8))
#     echo "Running with block size BK=$bk"
#     srun --nodes=1 --exclusive numactl --physcpubind 0-31 ./main -v -t 1 -n 5 -M 32 -N 32 -K $bk 1024 1024 1024
# done


#!/bin/bash

for i in {1..64}; do
    bk=$((i * 8))
    echo "Running with block size BK=$bk (2 threads on different cores)"
    OMP_PLACES=cores OMP_PROC_BIND=spread \
    srun --nodes=1 --exclusive numactl --physcpubind=0,1 \
        ./main -v -t 2 -n 5 -M 32 -N 32 -K $bk 1024 1024 1024
done