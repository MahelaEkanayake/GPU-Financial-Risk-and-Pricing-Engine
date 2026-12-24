# Experiment 01 — Learning Journal

## 1. Introduction to Parallel Computing

Parallel computing involves executing multiple independent
operations concurrently using available processing resources.

Sequential computing executes operations in sequence.

An operation can be parallelized when its execution does
not depend on the results of other operations being
executed concurrently.

### Experiment observation

For the operation:

B[i] = A[i] * 2

Each output element can be independently calculated.

Therefore, the operation is suitable for parallel execution.

## 2. CPU Architecture

A CPU is optimized for low-latency execution and complex
general-purpose workloads.

Important characteristics include:

- Sophisticated control logic.
- Branch prediction.
- Out-of-order execution.
- Cache hierarchy.
- Multiple powerful processing cores.

CPUs are particularly suitable for complex control flow
and diverse application workloads.

## 3. GPU Architecture

A GPU is optimized for high-throughput parallel execution.

NVIDIA GPUs organize processing resources into Streaming
Multiprocessors (SMs).

GPU execution uses groups of threads called warps.

A CUDA warp contains 32 threads.

### CPU vs GPU

CPU:
- Optimized for latency.
- Relatively few powerful cores.
- Complex instruction execution.

GPU:
- Optimized for throughput.
- Many execution resources.
- Designed for large-scale parallel workloads.

## 4. Heterogeneous Computing

Heterogeneous computing combines different processing
architectures to execute workloads efficiently.

In our financial computing engine:

CPU responsibilities:
- Application control.
- Input validation.
- Parameter configuration.
- Memory management.
- Result processing.

GPU responsibilities:
- Parallel financial simulations.
- Large-scale numerical calculations.
- Parallel result processing.

This allows us to use both processors according
to their architectural strengths.

## 5. Streaming Multiprocessors

Streaming Multiprocessors (SMs) are fundamental
execution units within NVIDIA GPUs.

Each SM contains execution resources, warp schedulers,
register files and shared memory.

Thread blocks are assigned to SMs for execution.

An SM can execute multiple thread blocks concurrently
when sufficient resources are available.

## 6. CUDA Cores

CUDA cores are arithmetic execution units within SMs.

They perform arithmetic operations such as floating-point
and integer calculations.

CUDA cores are not equivalent to complete CPU cores.

The NVIDIA RTX 5060 Laptop GPU has 3,328 CUDA cores.

## 7. Warps

CUDA organizes threads into groups called warps.

A warp contains 32 threads.

Threads within a warp execute instructions using the
Single Instruction, Multiple Threads (SIMT) model.

Each thread maintains its own execution state and operates
on its own data.

## 8. Warp Scheduling

Warp schedulers select ready warps and issue instructions
for execution on the SM.

The GPU can switch between eligible warps to hide memory
and execution latency.

This helps keep GPU execution resources occupied.

## 9. Warp Divergence

Warp divergence occurs when threads within the same warp
follow different conditional execution paths.

The GPU executes the applicable paths while masking
inactive threads.

Excessive divergence can reduce execution efficiency.

## 10. Vector Addition Execution Configuration

Experiment configuration:

- Total elements: 1,048,576
- Threads per block: 256
- Blocks: 4,096
- Warps per block: 8
- Total warps: 32,768

The GPU schedules these warps according to available
hardware resources.

## 11. Lessons Learned

- SMs execute assigned thread blocks.
- CUDA cores are arithmetic execution resources.
- A warp contains 32 threads.
- Warp schedulers select ready warps.
- SIMT allows many threads to execute common instructions.
- Warp divergence can reduce execution efficiency.
- GPU scheduling allows execution resources to hide latency.
