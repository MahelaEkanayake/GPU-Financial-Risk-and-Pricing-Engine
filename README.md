# GPU Financial Risk and Pricing Engine

A CUDA C++ project exploring GPU acceleration for financial computing, beginning with
Monte Carlo European option pricing. The project uses small, independently documented
experiments to build and validate the underlying GPU programming skills before integrating
them into the financial application.

## Project goals

- Learn parallel programming and NVIDIA CUDA C++.
- Build a sequential CPU reference implementation for financial calculations.
- Implement GPU-accelerated Monte Carlo option pricing.
- Validate numerical results against the Black-Scholes analytical model.
- Measure end-to-end performance, including data movement.
- Investigate GPU memory behavior, random-number generation, reduction and optimization.

## Target platform

| Component | Development environment |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU |
| GPU architecture | NVIDIA Blackwell |
| CUDA target | `sm_120` |
| CUDA Toolkit | 13.5 |
| Compiler | GCC/G++ 15.2 |
| Build system | Direct `nvcc` / `g++` commands initially; CMake can be introduced later |
| OS | Ubuntu 26.04 |

The table describes the development machine used for the experiments. Actual runtime
and benchmark results are recorded with the corresponding experiment.

## Repository organization

- `experiments/`: isolated learning and validation experiments.
- `docs/`: project-level architecture and design documentation.
- Each experiment contains its own README, learning notes, source code and measured
  results as applicable.

## Experiment status

| Experiment | Description | Status |
|---|---|---|
| 00 | CUDA environment validation | Completed |
| 01 | CUDA vector addition | Functional validation completed |
| 02 | GPU memory allocation and transfer benchmarking | Completed |
| 03 | Sequential CPU Monte Carlo option pricing | Implementation in progress |
| 04 | CUDA Monte Carlo option pricing | Planned |
| 05 | GPU random-number generation and parallel reduction | Planned |
| 06 | CPU/GPU validation and performance analysis | Planned |
| 07 | CUDA optimization | Planned |

## Build and run the current CPU reference

From the repository root:

```bash
mkdir -p experiments/03-cpu-monte-carlo-option-pricing/build

g++ -std=c++17 -O3 -Wall -Wextra -Wpedantic \
    experiments/03-cpu-monte-carlo-option-pricing/src/monte_carlo_cpu.cpp \
    -o experiments/03-cpu-monte-carlo-option-pricing/build/monte_carlo_cpu
```

Run one million paths with the default seed:

```bash
./experiments/03-cpu-monte-carlo-option-pricing/build/monte_carlo_cpu
```

Run a chosen number of paths and seed:

```bash
./experiments/03-cpu-monte-carlo-option-pricing/build/monte_carlo_cpu 5000000 20261224
```

For the planned 1M / 5M / 10M workload series, see
`experiments/03-cpu-monte-carlo-option-pricing/README.md`.

The CPU implementation prices European call and put options using Monte Carlo simulation
and reports Black-Scholes reference prices, Monte Carlo standard errors and elapsed time.
See the Experiment 03 README for the model assumptions and validation procedure.

## Development workflow

Each experiment follows this cycle:

1. Study the relevant concept.
2. Define the problem and expected behavior.
3. Implement a small, focused experiment.
4. Compile with warnings enabled.
5. Run functional and numerical validation.
6. Measure performance when relevant.
7. Document actual results and observations.
8. Commit the verified changes.

Do not record planned results as measured results. Hardware-specific measurements should
include the hardware, toolkit version, workload size and timing methodology.
