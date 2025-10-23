# #!/bin/bash

# for ((bk=32; bk<=512; bk+=16)); do
#     echo "Running with block size BK=$bk"
#     srun --nodes=1 --exclusive numactl --physcpubind 0-31 ./main -v -t 1 -n 5 -M 256 -N 256 -K $bk 2048 2048 2048
# done


#!/bin/bash

for ((bk=32; bk<=512; bk+=16)); do
    echo "Running with block size BK=$bk (2 threads on different cores)"
    OMP_PLACES=cores OMP_PROC_BIND=spread \
    srun --nodes=1 --exclusive numactl --physcpubind=0,1 \
        ./main -v -t 2 -n 5 -M 256 -N 256 -K $bk 2048 2048 2048
done