# #!/bin/bash

# for ((bk=128; bk<=1024; bk+=128)); do
#     echo "Running with block size BK=$bk"
#     srun --nodes=1 --exclusive numactl --physcpubind=0-15 ./main -v -t 1 -n 1 -M 2048 -N 2048 -K $bk 2048 2048 2048
# done


# #!/bin/bash

# for ((bk=64; bk<=1024; bk+=64)); do
#     echo "Running with block size BK=$bk (2 threads on different cores)"
#     OMP_PLACES=cores OMP_PROC_BIND=spread \
#     srun --nodes=1 --exclusive numactl --physcpubind=0,1 \
#         ./main -v -t 2 -n 3 -M 1024 -N 1024 -K $bk 4096 4096 4096
# done

#!/bin/bash

for ((bk=64; bk<=1024; bk+=64)); do
    echo "Running with block size BK=$bk (2 threads on different cores)"
    OMP_PLACES=cores OMP_PROC_BIND=spread \
    srun --nodes=1 --exclusive numactl --physcpubind=0,1,2,3 \
        ./main -v -t 4 -n 3 -M 512 -N 512 -K $bk 4096 4096 4096
done