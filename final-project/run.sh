#!/bin/bash

: ${NODES:=4}

salloc -N $NODES --partition class1 --exclusive --gres=gpu:4   \
	mpirun --bind-to none -mca btl ^openib -npernode 1 \
		--oversubscribe -quiet \
		nsys profile \
	      --trace=cuda,mpi,osrt \
	      --cudabacktrace=all \
	      -o nsys_%h_%p \
		./main $@ -n 128
