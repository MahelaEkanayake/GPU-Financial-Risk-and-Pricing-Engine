# Experiment 03 — Learning Journal

## 1. Monte Carlo Simulation

Monte Carlo simulation estimates a quantity by repeatedly sampling from a probability
model and aggregating the resulting observations.

For option pricing, each path represents one possible terminal underlying price.
The option payoff is calculated from that terminal price. The average discounted payoff
estimates the option's present value under the risk-neutral model.

## 2. Geometric Brownian Motion

Under constant risk-free rate `r` and volatility `sigma`, the terminal price in the
single-period GBM model is:

`S_T = S_0 * exp((r - 0.5 * sigma^2) * T + sigma * sqrt(T) * Z)`

where `Z ~ N(0, 1)`.

The implementation uses the exact terminal-value expression, so it does not need to
simulate intermediate time steps for this European option experiment.

## 3. European Option Payoffs

Discounted call payoff:

`exp(-r*T) * max(S_T - K, 0)`

Discounted put payoff:

`exp(-r*T) * max(K - S_T, 0)`

The call and put payoffs are calculated from the same simulated terminal price on each
path. This reuses the random draw and keeps the two payoff streams aligned by path.

## 4. Black-Scholes Reference

For a non-dividend-paying underlying:

`d1 = (ln(S0/K) + (r + 0.5*sigma^2)*T) / (sigma*sqrt(T))`

`d2 = d1 - sigma*sqrt(T)`

Call:

`C = S0*N(d1) - K*exp(-r*T)*N(d2)`

Put:

`P = K*exp(-r*T)*N(-d2) - S0*N(-d1)`

`N(x)` is the standard normal cumulative distribution function. The implementation
evaluates it using `0.5 * erfc(-x / sqrt(2))`.

## 5. Random Number Generation

The CPU reference uses:

- `std::mt19937_64` as the pseudorandom number engine.
- `std::normal_distribution<double>` to generate standard-normal samples.
- A fixed default seed (`20261224`) for repeatable runs.

A fixed seed provides reproducibility with the same standard-library implementation.
The C++ standard does not require `std::normal_distribution` to produce identical
sequences across different library implementations.

## 6. Online Statistics and Standard Error

The implementation uses Welford's online algorithm to update the sample mean and sum
of squared deviations without storing every payoff.

For `N` samples with sample standard deviation `s`, the standard error of the sample mean is:

`SE = s / sqrt(N)`

The standard error estimates Monte Carlo sampling uncertainty. It is not a guarantee
that one particular run must fall within a fixed number of standard errors of the
analytical price.

## 7. CPU Timing

`std::chrono::steady_clock` measures elapsed wall-clock time around the simulation loop.
The measured interval includes random-number generation, terminal-price calculation,
discounted payoff calculation and online statistics updates. It excludes initialization,
analytical pricing and output formatting.

Throughput is:

`paths_per_second = number_of_paths / elapsed_seconds`

## 8. Implementation Status

The initial sequential CPU implementation is in `src/monte_carlo_cpu.cpp`.

Local compilation, smoke testing and target-machine benchmark results must be recorded
before this experiment is marked complete.

## 9. Experimental Observations

Pending target-machine runs.

## 10. Lessons Learned

To be completed after verification and performance measurements.
