# Experiment 02 — GPU Memory Management and Transfer Benchmarking

## 1. Objective

Understand CUDA memory allocation, host-device transfers and GPU timing, then measure
how data movement compares with the execution time of a simple GPU kernel.

## 2. Learning objectives

- Distinguish host memory from device global memory.
- Understand registers, shared memory and pinned host memory.
- Allocate and release device memory.
- Transfer data from host to device and device to host.
- Use asynchronous copies with pinned host memory and a CUDA stream.
- Measure transfer and kernel intervals with CUDA Events.
- Compare component timings with end-to-end execution time.
- Calculate effective host-device payload bandwidth.

## 3. Experiments

### 2.1 — Device memory allocation

Source: `src/memory_allocation.cu`

The program allocates input and output buffers in device memory, copies eight `float`
values to the GPU, multiplies each value by two in a CUDA kernel, copies the results
back, validates them and releases the allocations.

### 2.2 — Host-device transfer and kernel benchmark

Source: `src/memory_transfer.cu`

The program uses pinned host buffers (`cudaMallocHost`), device buffers (`cudaMalloc`),
a CUDA stream, asynchronous copies (`cudaMemcpyAsync`) and CUDA Events. It performs
five warm-up iterations and averages 30 timing iterations for each measured interval.

The benchmark measures H2D transfer, kernel execution, D2H transfer and a sequential
H2D-kernel-D2H end-to-end sequence. The component intervals are timed independently;
therefore their averages are not required to sum exactly to the separately measured
end-to-end average.

## 4. Hardware and software

- GPU: NVIDIA GeForce RTX 5060 Laptop GPU
- Architecture: NVIDIA Blackwell
- CUDA Toolkit: 13.5.79
- Compilation target: `sm_120`
- Kernel: `output[i] = input[i] * 2.0f`
- Threads per block: 256
- Timing repetitions: 30, after five warm-up iterations

## 5. Results

All three workload sizes passed output validation with zero errors.

| Elements | Payload per array | H2D (ms) | Kernel (ms) | D2H (ms) | End-to-end (ms) |
|---:|---:|---:|---:|---:|---:|
| 1,000,000 | 4,000,000 bytes | 0.198096 | 0.0107819 | 0.236349 | 0.451925 |
| 5,000,000 | 20,000,000 bytes | 1.00016 | 0.125547 | 1.19956 | 2.30885 |
| 10,000,000 | 40,000,000 bytes | 1.96352 | 0.237036 | 2.36400 | 4.61361 |

Raw measurements: `results/memory_transfer.csv`

Memory allocation validation: `results/memory_allocation.txt`

## 6. Effective transfer bandwidth

Effective payload bandwidth is calculated as:

`bandwidth (GB/s) = bytes transferred / elapsed seconds / 1e9`

| Elements | H2D (GB/s) | D2H (GB/s) |
|---:|---:|---:|
| 1,000,000 | 20.19 | 16.92 |
| 5,000,000 | 20.00 | 16.67 |
| 10,000,000 | 20.37 | 16.92 |

These are effective host-device payload rates for this benchmark, not measurements of
the GPU's internal VRAM bandwidth.

## 7. Observations

For the 10-million-element case, the separately measured H2D and D2H intervals are
much longer than the kernel interval. This simple element-wise operation performs
little arithmetic per byte transferred, so communication is a large portion of the
end-to-end time.

The result motivates keeping reusable data and intermediate calculations on the GPU
when designing the Monte Carlo engine. It does not prove that every GPU workload is
transfer-bound; the balance depends on the algorithm and amount of computation per byte.

## 8. Limitations

- The benchmark uses a simple multiply-by-two kernel, not a representative financial kernel.
- H2D, kernel and D2H times are measured separately, while end-to-end timing captures
  the sequential pipeline. Component averages can differ slightly from the total.
- Timing results depend on GPU clocks, power state, system load, driver, toolkit and
  host memory configuration.
- This experiment does not measure transfer-computation overlap.

## 9. Conclusion

The allocation test and all three transfer benchmark workloads passed validation.
The experiment demonstrated pinned host memory, asynchronous copies, CUDA Events and
effective transfer bandwidth measurement. It also showed why overall GPU application
performance must include data movement, not only kernel execution.

## Status

Completed — functional validation and benchmark measurements recorded.
