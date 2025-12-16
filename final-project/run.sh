#!/bin/bash

: ${NODES:=4}

salloc -N $NODES  --nodelist=a00,a01,a02,a03  --partition class1 --exclusive --gres=gpu:4   \
	mpirun --bind-to none -mca btl ^openib -npernode 1 \
		--oversubscribe -quiet \
		./main $@ -n 1024 -w

# nsys profile \
# 	      --trace=cuda,mpi,osrt \
# 	      --cudabacktrace=all \
# 	      -o nsys_%h_%p \