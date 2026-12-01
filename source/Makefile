# Assignment 4 -- CUDA / OpenMP
# Builds one binary that runs on V100 (sm_70), A100 (sm_80) and H100 (sm_90).
GENCODE ?= -gencode arch=compute_70,code=sm_70 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_90,code=[sm_90,compute_90]
NVCC  ?= $(shell which nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
CXX   ?= g++
CXXFLAGS  = -O3 -fopenmp
NVFLAGS   = -O3 $(GENCODE) -std=c++14 -Xcompiler "-O3 -fopenmp" -lgomp

all: matpow_seq dot_seq matpow_gpu dot_gpu matpow_hetero dot_hetero

matpow_seq: matpow_seq.cpp common.h
	$(CXX) $(CXXFLAGS) -o $@ $<
dot_seq: dot_seq.cpp common.h
	$(CXX) $(CXXFLAGS) -o $@ $<
matpow_gpu: matpow_gpu.cu kernels.cuh common.h
	$(NVCC) $(NVFLAGS) -o $@ $<
dot_gpu: dot_gpu.cu kernels.cuh common.h
	$(NVCC) $(NVFLAGS) -o $@ $<
matpow_hetero: matpow_hetero.cu kernels.cuh common.h
	$(NVCC) $(NVFLAGS) -o $@ $<
dot_hetero: dot_hetero.cu kernels.cuh common.h
	$(NVCC) $(NVFLAGS) -o $@ $<

clean:
	rm -f matpow_seq dot_seq matpow_gpu dot_gpu matpow_hetero dot_hetero
.PHONY: all clean
