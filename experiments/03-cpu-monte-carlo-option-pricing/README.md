# Experiment 03 — CPU Monte Carlo European Option Pricing

## 1. Objective

Implement a sequential CPU reference for European call and put option pricing using
Monte Carlo simulation. This CPU implementation will provide a numerical reference
for the later CUDA implementation.

## 2. Scope and model assumptions

The experiment prices European options under a single-period Geometric Brownian Motion
(GBM) model with constant parameters:

- No dividends.
- Constant continuously compounded risk-free rate.
- Constant annualized volatility.
- One maturity date.
- European exercise at maturity.

It is a learning and performance-comparison model, not a production trading or risk system.

## 3. Mathematical model

The terminal underlying price is simulated using the exact terminal-value solution
of the constant-parameter GBM model:

`S_T = S_0 * exp((r - 0.5 * sigma^2) * T + sigma * sqrt(T) * Z)`

where `Z` is a standard normal random variable.

Discounted European call payoff:

`X_call = exp(-r*T) * max(S_T - K, 0)`

Discounted European put payoff:

`X_put = exp(-r*T) * max(K - S_T, 0)`

The Monte Carlo estimate is the sample mean of the discounted payoffs:

`V_hat = (1 / N) * sum(X_i)`

The standard error of the estimate is:

`SE = sample_standard_deviation(X_i) / sqrt(N)`

The Black-Scholes analytical call and put prices are calculated independently and used
as numerical reference values.

## 4. Implementation

Source: `src/monte_carlo_cpu.cpp`

Implementation details:

- C++17.
- `std::mt19937_64` pseudorandom generator.
- `std::normal_distribution<double>` for standard-normal samples.
- One normal draw per simulated path; the same path is used to calculate both call and put payoffs.
- Online Welford statistics for each payoff stream, avoiding storage of all simulated payoffs.
- `std::chrono::steady_clock` for elapsed CPU wall-clock time.
- Black-Scholes reference prices computed using the standard normal CDF via `std::erfc`.

Default option parameters:

| Parameter | Value |
|---|---:|
| Spot price (`S0`) | 100.0 |
| Strike (`K`) | 100.0 |
| Risk-free rate (`r`) | 0.05 |
| Volatility (`sigma`) | 0.20 |
| Maturity (`T`) | 1.0 year |
| Default paths | 1,000,000 |
| Default seed | 20261224 |

## 5. Build

From the repository root:

```bash
mkdir -p experiments/03-cpu-monte-carlo-option-pricing/build

g++ -std=c++17 -O3 -Wall -Wextra -Wpedantic \
    experiments/03-cpu-monte-carlo-option-pricing/src/monte_carlo_cpu.cpp \
    -o experiments/03-cpu-monte-carlo-option-pricing/build/monte_carlo_cpu
```

## 6. Run

Default run (1 million paths, fixed default seed):

```bash
./experiments/03-cpu-monte-carlo-option-pricing/build/monte_carlo_cpu
```

Specify path count and seed:

```bash
./experiments/03-cpu-monte-carlo-option-pricing/build/monte_carlo_cpu 5000000 20261224
```

The first optional argument is the number of paths (minimum 2); the second is the
pseudorandom generator seed. Reusing a seed makes runs reproducible with the same
standard-library implementation. The exact sequence produced by
`std::normal_distribution` is not guaranteed to be identical across different
standard-library implementations.

## 7. Verification and benchmark runs

Start with a small smoke test:

```bash
./experiments/03-cpu-monte-carlo-option-pricing/build/monte_carlo_cpu 100000 20261224
```

Then run the planned workload sizes:

```bash
RESULTS=experiments/03-cpu-monte-carlo-option-pricing/results/cpu_benchmark.txt
: > "$RESULTS"

for paths in 1000000 5000000 10000000; do
    echo "===== paths: $paths =====" | tee -a "$RESULTS"
    ./experiments/03-cpu-monte-carlo-option-pricing/build/monte_carlo_cpu \\
        "$paths" 20261224 | tee -a "$RESULTS"
done
```

The saved output contains the numerical estimates, standard errors, elapsed CPU time and
throughput for each workload. The results file should be committed only after it has
been generated on the target development machine.

## 8. Output and numerical validation

For both call and put options, the program reports:

- Monte Carlo price.
- Monte Carlo standard error.
- Black-Scholes reference price.
- Absolute pricing error.
- Absolute error measured in standard-error units.

The Monte Carlo estimate is stochastic. The error-to-standard-error ratio is a diagnostic,
not a deterministic pass/fail threshold. A larger path count generally reduces standard
error approximately in proportion to `1 / sqrt(N)`, although an individual estimate need
not move monotonically closer to the analytical price.

## 9. Timing methodology

The elapsed time covers the simulation loop, including random-number generation,
terminal-price calculation, payoff calculation and online statistics updates.

It excludes generator initialization, input parsing, Black-Scholes reference calculation
and console output. CPU throughput is reported as paths per second.

Record measurements from the target development machine before using them in the
CPU/GPU performance comparison.

## 10. Planned verification

- Compile with warnings enabled.
- Run a small smoke test (for example, 100,000 paths).
- Run 1M, 5M and 10M path workloads with a fixed seed.
- Confirm finite prices and non-negative standard errors.
- Compare both Monte Carlo estimates with Black-Scholes references.
- Record execution time and throughput.

## 11. Results

Local verification and target-machine benchmark results are pending. Do not copy
measurements from another machine into this experiment's results.

## Status

Initial CPU reference implementation added. Run verification on the development
machine and record its benchmark results before marking the experiment complete.
