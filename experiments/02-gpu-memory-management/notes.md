# Experiment 02 — Learning Journal

## 1. Introduction to GPU Memory

GPU memory management is an important aspect of CUDA programming.

A CUDA application uses different memory spaces to store application data, intermediate calculations and computation results.

The main memory types include:

- Host Memory
- Global Memory
- Registers
- Shared Memory
- Pinned Host Memory

Each memory type has different characteristics, capacity, accessibility and performance implications.

Efficient memory management helps minimize memory access latency and unnecessary CPU-GPU data transfers.

## 2. Host Memory

Host memory refers to the system RAM used by the CPU.

In CUDA applications, host memory stores application data before transferring it to the GPU.

Example:

```cpp
std::vector<float> h_input(N);
std::vector<float> h_output(N);
```

The prefix `h_` is a naming convention used to identify host-side variables.

Characteristics:

- Located in system RAM.
- Directly accessible by CPU code.
- Used for application inputs and outputs.
- Data can be transferred between host and device memory using CUDA runtime APIs.

Host memory is separate from the GPU's dedicated device memory.

## 3. Device Global Memory

Global memory is the GPU's main device memory, backed by dedicated VRAM.

It is accessible by GPU threads across different thread blocks.

Example:

```cpp
float* d_input = nullptr;

cudaMalloc(
    reinterpret_cast<void**>(&d_input),
    bytes
);
```

The prefix `d_` is a naming convention used to identify device-side pointers.

Characteristics:

- Located in GPU device memory.
- Large capacity compared with on-chip registers and shared memory.
- Accessible across thread blocks.
- Higher access latency than registers and shared memory.
- Used to store large datasets and computation results.

In our vector addition experiment, the input and output arrays were allocated in global memory.

## 4. Registers

Registers are fast storage resources available to individual GPU threads.

They are commonly used to store:

- Temporary variables.
- Intermediate calculation results.
- Frequently accessed values.
- Thread-specific data.

Example:

```cpp
__global__ void calculate()
{
    float a = 10.0f;
    float b = 20.0f;

    float result = a + b;
}
```

The compiler may place these variables in registers when sufficient register resources are available.

Characteristics:

- Private to individual threads.
- Very low access latency.
- Limited availability.
- Located within the SM's register resources.

Excessive register usage can reduce the number of simultaneously resident warps on an SM.

## 5. Shared Memory

Shared memory is a relatively small, fast, on-chip memory resource available to threads within the same thread block.

It allows threads in a block to share and reuse data.

Example:

```cpp
__global__ void example()
{
    __shared__ float sharedData[256];

    int index = threadIdx.x;

    sharedData[index] = index;

    __syncthreads();
}
```

The `__shared__` qualifier declares shared memory.

`__syncthreads()` establishes a block-level synchronization barrier.

Characteristics:

- Located on the SM.
- Shared among threads in the same block.
- Lower access latency than global memory.
- Limited capacity.
- Useful for data reuse and cooperation between threads.

Shared memory is particularly useful in algorithms involving parallel reduction, matrix operations and data reuse.

## 6. Pinned Host Memory

Pinned host memory is page-locked system RAM that cannot be swapped out by the operating system while allocated.

CUDA can use pinned memory for more efficient CPU-GPU data transfers.

Example:

```cpp
float* h_data = nullptr;

cudaMallocHost(
    reinterpret_cast<void**>(&h_data),
    bytes
);
```

Pinned memory is especially useful when implementing asynchronous data transfers using:

```cpp
cudaMemcpyAsync()
```

Characteristics:

- Located in system RAM.
- Page-locked by the operating system.
- Supports efficient DMA-based transfers.
- Useful for asynchronous CPU-GPU communication.
- Can enable overlapping data transfers and GPU computation.

Pinned memory should be used carefully because excessive page locking can reduce the memory available to the operating system.

It is particularly useful when transferring large datasets repeatedly.

## 7. CUDA Memory Allocation

CUDA provides runtime functions to allocate and release GPU memory.

### 7.1 cudaMalloc()

Allocates memory in GPU device memory.

Example:

```cpp
float* d_input = nullptr;

cudaMalloc(
    reinterpret_cast<void**>(&d_input),
    bytes
);
```

The allocated memory is accessed through a device pointer.

### 7.2 cudaMemcpy()

Transfers data between host and device memory.

Example:

```cpp
cudaMemcpy(
    d_input,
    h_input.data(),
    bytes,
    cudaMemcpyHostToDevice
);
```

### 7.3 cudaFree()

Releases previously allocated GPU memory.

Example:

```cpp
cudaFree(d_input);
```

Releasing unused device allocations is important for avoiding unnecessary GPU memory consumption.

### 7.4 Memory Allocation Experiment

Experiment: CUDA Memory Allocation

Source:

`src/memory_allocation.cu`

The experiment implements:

1. Allocate input and output buffers in GPU memory.
2. Transfer input data from host to device.
3. Execute a GPU multiplication kernel.
4. Transfer results from device to host.
5. Validate the results.
6. Release GPU memory.

Experiment configuration:

- Number of elements: 8
- Data type: float
- Memory per array: 32 bytes
- Number of device arrays: 2
- Total device allocation: 64 bytes
- Operation: Multiply each input element by 2.

Functional execution and validation: PASS. All eight output elements matched the expected results.

## 8. Host-Device Data Transfers

CUDA provides mechanisms for transferring data between system RAM and GPU memory.

Two important transfer directions are:

### 8.1 Host to Device (H2D)

Transfers data from CPU memory to GPU memory.

```cpp
cudaMemcpy(
    d_input,
    h_input,
    bytes,
    cudaMemcpyHostToDevice
);
```

### 8.2 Device to Host (D2H)

Transfers computation results from GPU memory to CPU memory.

```cpp
cudaMemcpy(
    h_output,
    d_output,
    bytes,
    cudaMemcpyDeviceToHost
);
```

### 8.3 Transfer Overhead

CPU-GPU transfers introduce additional latency and consume available memory bandwidth.

Even when GPU computation executes quickly, transferring large datasets can become a performance bottleneck.

Optimization considerations:

- Minimize unnecessary data transfers.
- Keep reusable data in GPU memory whenever practical.
- Avoid repeatedly transferring the same input data.
- Transfer only the results required by the CPU.
- Investigate asynchronous transfers where appropriate.

For our Monte Carlo financial engine, we should aim to transfer simulation inputs to the GPU, perform as much computation as practical on the device, and retrieve only the required results.

## 9. CUDA Events and Timing

CUDA provides event APIs for measuring GPU execution time.

CUDA kernels execute asynchronously with respect to the CPU, so ordinary CPU timers require careful synchronization when measuring GPU execution.

CUDA events allow us to measure elapsed time on the GPU execution timeline.

Important APIs:

- `cudaEventCreate()`
- `cudaEventRecord()`
- `cudaEventSynchronize()`
- `cudaEventElapsedTime()`
- `cudaEventDestroy()`

Conceptual example:

```cpp
cudaEvent_t start;
cudaEvent_t stop;

cudaEventCreate(&start);
cudaEventCreate(&stop);

cudaEventRecord(start);

// Execute GPU kernel
myKernel<<<blocks, threads>>>();

cudaEventRecord(stop);

cudaEventSynchronize(stop);

float elapsedMs = 0.0f;

cudaEventElapsedTime(
    &elapsedMs,
    start,
    stop
);

cudaEventDestroy(start);
cudaEventDestroy(stop);
```

CUDA events can be used to measure:

- GPU kernel execution time.
- GPU operations within a stream.
- Data transfer time.
- Overall GPU execution sequences.

For accurate benchmarking, kernel warm-up, synchronization and repeated measurements should be considered.

We should distinguish kernel execution time from total application time, which can also include CPU processing, memory allocation and data transfers.

The CUDA Events timing workflow was implemented and measured in the transfer benchmark; the recorded measurements appear in the experiment README and CSV results.

## 10. Performance Observations

### 10.1 Memory Transfer Benchmark

A CUDA memory transfer benchmark was implemented using pinned host memory, asynchronous transfers and CUDA Events.

The experiment measured:

- Host-to-Device transfer time.
- GPU kernel execution time.
- Device-to-Host transfer time.
- End-to-end execution time.

Each measurement was averaged over 30 iterations, following five warm-up iterations.

### 10.2 Benchmark Configuration

GPU: NVIDIA GeForce RTX 5060 Laptop GPU

CUDA Toolkit: 13.5.79

Compilation target: SM 120

Threads per block: 256

Kernel operation:

Output[i] = Input[i] * 2

### 10.3 Benchmark Results

| Metric | 1M elements | 5M elements | 10M elements |
|---|---:|---:|---:|
| H2D (ms) | 0.1981 | 1.0002 | 1.9635 |
| Kernel (ms) | 0.0108 | 0.1255 | 0.2370 |
| D2H (ms) | 0.2363 | 1.1996 | 2.3640 |
| End-to-end (ms) | 0.4519 | 2.3088 | 4.6136 |
| Validation errors | 0 | 0 | 0 |

### 10.4 Effective Transfer Bandwidth

Effective bandwidth was calculated using:

Bandwidth = Transferred Data Size / Transfer Time

| Workload | H2D (GB/s) | D2H (GB/s) |
|---|---:|---:|
| 1M | 20.19 | 16.92 |
| 5M | 20.00 | 16.67 |
| 10M | 20.37 | 16.92 |

The measured transfer bandwidth remained relatively consistent across different workload sizes.

These values represent effective host-device payload transfer rates.

### 10.5 Performance Analysis

Memory transfers accounted for most of the measured end-to-end execution time.

For the 10-million-element workload:

- H2D transfer: 1.9635 ms.
- Kernel execution: 0.2370 ms.
- D2H transfer: 2.3640 ms.
- End-to-end execution: 4.6136 ms.

This demonstrates that data movement can dominate overall execution time, even when GPU computation is relatively fast.

The H2D, kernel and D2H measurements were collected independently. Their averages therefore do not necessarily sum exactly to the separately measured end-to-end average.

### 10.6 Architectural Implications

The benchmark motivates minimizing unnecessary host-device communication in our financial engine.

For the Monte Carlo simulation:

1. Transfer financial parameters to the GPU.
2. Generate random numbers directly on the GPU.
3. Calculate simulated stock prices on the GPU.
4. Calculate option payoffs on the GPU.
5. Perform parallel reduction on the GPU.
6. Transfer final results to the CPU.

This architecture avoids transferring large intermediate datasets between host and device memory.

### 10.7 Experiment Conclusion

The memory transfer benchmark successfully demonstrated:

- Host-to-device transfers.
- Device-to-host transfers.
- CUDA event timing.
- Pinned host memory.
- Asynchronous memory transfers.
- Kernel execution measurement.
- Effective transfer bandwidth calculation.

All three workloads passed functional validation.

The experiment demonstrated the importance of data movement optimization in GPU applications.

## 11. Lessons Learned

- GPU global memory is separate from system RAM.
- cudaMalloc() allocates device memory.
- cudaMemcpy() transfers data between host and device.
- cudaFree() releases device allocations.
- Pinned memory supports efficient asynchronous transfers.
- CUDA Events can measure operations on the GPU execution timeline.
- Transfer overhead can dominate simple GPU workloads.
- Keeping reusable data on the GPU can improve overall application efficiency.
- Performance must be evaluated using end-to-end measurements, not kernel execution time alone.

## 12. References

- NVIDIA CUDA Programming Guide:
  https://docs.nvidia.com/cuda/cuda-programming-guide/

- NVIDIA CUDA Runtime API:
  https://docs.nvidia.com/cuda/cuda-runtime-api/

## Status

CUDA memory allocation: Completed.

Host-device transfer benchmark: Completed.

CUDA event timing: Completed.

Performance analysis: Completed.

Experiment 02: Completed — allocation, transfer timing, validation and performance observations documented.