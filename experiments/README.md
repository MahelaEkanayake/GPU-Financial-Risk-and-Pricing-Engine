# GPU Programming Experiments

This directory contains independent experiments conducted while developing the
GPU Financial Risk and Pricing Engine.

## Development methodology

Every experiment follows this workflow:

1. Theoretical study
2. Problem definition
3. Design
4. Implementation
5. Compilation
6. Functional and numerical testing
7. Performance analysis, where applicable
8. Documentation
9. Git commit

## Experiment structure

Each experiment should contain the files relevant to its scope:

- `README.md`: objectives, implementation details and status
- `notes.md`: technical explanations and learning notes
- `src/`: experiment source code
- `results/`: measured outputs, test records and benchmark data

Build products belong in an experiment-local `build/` directory and must not be committed.

## Experiment roadmap

| ID | Experiment | Status |
|---|---|---|
| 00 | CUDA environment validation | Completed |
| 01 | CUDA vector addition | Functional validation completed |
| 02 | GPU memory allocation and transfer benchmarking | Completed |
| 03 | CPU Monte Carlo option pricing | Implementation in progress |
| 04 | CUDA Monte Carlo option pricing | Planned |
| 05 | GPU random-number generation and parallel reduction | Planned |
| 06 | CPU/GPU numerical validation and benchmarking | Planned |
| 07 | CUDA performance optimization | Planned |

## Status

Experiments 00–02 established the CUDA development environment, verified a first CUDA kernel,
and measured host-device transfer and kernel execution times. Experiment 03 develops the
sequential CPU reference model that will be used to validate the CUDA financial implementation.
