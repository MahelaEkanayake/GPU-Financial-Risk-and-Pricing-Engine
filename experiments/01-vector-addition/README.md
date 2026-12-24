# Experiment 01 — CUDA Vector Addition

## 1. Objective

Understand fundamental GPU programming concepts by
implementing vector addition using NVIDIA CUDA C++.

## 2. Learning Objectives

- Understand parallel computing.
- Understand CPU and GPU execution models.
- Understand GPU threads.
- Understand CUDA thread indexing.
- Understand blocks, grids and warps.
- Understand host and device memory.
- Understand CPU-GPU data transfers.
- Implement and execute a CUDA kernel.

## 3. Problem Definition

Given two input vectors:

A = [a0, a1, ..., an]
B = [b0, b1, ..., bn]

Calculate:

C[i] = A[i] + B[i]

## 4. Implementation

Implemented CUDA vector addition using a GPU kernel.

Source:
src/vector_add.cu

The implementation uses:
- cudaMalloc()
- cudaMemcpy()
- CUDA kernel launch
- cudaDeviceSynchronize()
- cudaFree()

## 5. Functional Testing

Result: PASS

Elements processed: 1,048,576
Threads per block: 256
Blocks: 4,096
Validation errors: 0

All calculated elements matched the expected CPU results.

## 6. Performance Analysis

Performance benchmarking pending.

## 7. Technical Observations

The GPU successfully executed the vector addition kernel.

Each logical CUDA thread calculated one output element.

The execution configuration contained 4,096 blocks,
with 256 threads per block.

## 8. Conclusion

Successfully implemented and executed the first CUDA
program on the NVIDIA RTX 5060.

Fundamental CUDA kernel execution and CPU-GPU memory
transfers were demonstrated.

## Status

Functional implementation completed.
Performance analysis pending.

