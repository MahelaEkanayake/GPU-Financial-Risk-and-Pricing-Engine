#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace finrisk {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr std::uint64_t kDefaultPaths = 1'000'000;
constexpr std::uint64_t kDefaultSeed = 20261224;

struct OptionParameters {
    double spot = 100.0;       // S0: current underlying price
    double strike = 100.0;    // K: option strike
    double risk_free_rate = 0.05; // r: continuously compounded annual rate
    double volatility = 0.20; // sigma: annualized volatility
    double maturity = 1.0;     // T: years
};

class RunningStatistics {
public:
    void add(double value) noexcept {
        ++count_;
        const double delta = value - mean_;
        mean_ += delta / static_cast<double>(count_);
        const double delta_after_update = value - mean_;
        sum_squared_deviations_ += delta * delta_after_update;
    }

    [[nodiscard]] std::uint64_t count() const noexcept {
        return count_;
    }

    [[nodiscard]] double mean() const noexcept {
        return mean_;
    }

    [[nodiscard]] double sample_variance() const {
        if (count_ < 2) {
            throw std::logic_error("At least two samples are required for variance.");
        }
        return sum_squared_deviations_ / static_cast<double>(count_ - 1);
    }

    [[nodiscard]] double standard_error() const {
        return std::sqrt(sample_variance() / static_cast<double>(count_));
    }

private:
    std::uint64_t count_ = 0;
    double mean_ = 0.0;
    double sum_squared_deviations_ = 0.0;
};

struct PricingResult {
    double monte_carlo_price = 0.0;
    double standard_error = 0.0;
    double black_scholes_price = 0.0;
    double absolute_error = 0.0;
    double error_in_standard_errors = 0.0;
};

struct BenchmarkResult {
    std::uint64_t paths = 0;
    std::uint64_t seed = 0;
    double elapsed_seconds = 0.0;
    double paths_per_second = 0.0;
    PricingResult call;
    PricingResult put;
};

void validate_parameters(const OptionParameters& p) {
    if (!std::isfinite(p.spot) || p.spot <= 0.0) {
        throw std::invalid_argument("Spot price must be finite and greater than zero.");
    }
    if (!std::isfinite(p.strike) || p.strike <= 0.0) {
        throw std::invalid_argument("Strike price must be finite and greater than zero.");
    }
    if (!std::isfinite(p.risk_free_rate)) {
        throw std::invalid_argument("Risk-free rate must be finite.");
    }
    if (!std::isfinite(p.volatility) || p.volatility <= 0.0) {
        throw std::invalid_argument("Volatility must be finite and greater than zero.");
    }
    if (!std::isfinite(p.maturity) || p.maturity <= 0.0) {
        throw std::invalid_argument("Maturity must be finite and greater than zero.");
    }
}

double standard_normal_cdf(double x) noexcept {
    return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

double black_scholes_call(const OptionParameters& p) {
    validate_parameters(p);
    const double sqrt_t = std::sqrt(p.maturity);
    const double sigma_sqrt_t = p.volatility * sqrt_t;
    const double d1 =
        (std::log(p.spot / p.strike)
         + (p.risk_free_rate + 0.5 * p.volatility * p.volatility) * p.maturity)
        / sigma_sqrt_t;
    const double d2 = d1 - sigma_sqrt_t;
    const double discount = std::exp(-p.risk_free_rate * p.maturity);

    return p.spot * standard_normal_cdf(d1)
         - p.strike * discount * standard_normal_cdf(d2);
}

double black_scholes_put(const OptionParameters& p) {
    validate_parameters(p);
    const double sqrt_t = std::sqrt(p.maturity);
    const double sigma_sqrt_t = p.volatility * sqrt_t;
    const double d1 =
        (std::log(p.spot / p.strike)
         + (p.risk_free_rate + 0.5 * p.volatility * p.volatility) * p.maturity)
        / sigma_sqrt_t;
    const double d2 = d1 - sigma_sqrt_t;
    const double discount = std::exp(-p.risk_free_rate * p.maturity);

    return p.strike * discount * standard_normal_cdf(-d2)
         - p.spot * standard_normal_cdf(-d1);
}

PricingResult make_pricing_result(
    const RunningStatistics& stats,
    double analytical_price
) {
    PricingResult result;
    result.monte_carlo_price = stats.mean();
    result.standard_error = stats.standard_error();
    result.black_scholes_price = analytical_price;
    result.absolute_error = std::abs(result.monte_carlo_price - analytical_price);
    result.error_in_standard_errors =
        result.standard_error > 0.0
            ? result.absolute_error / result.standard_error
            : std::numeric_limits<double>::infinity();
    return result;
}

BenchmarkResult run_monte_carlo(
    const OptionParameters& p,
    std::uint64_t paths,
    std::uint64_t seed
) {
    validate_parameters(p);
    if (paths < 2) {
        throw std::invalid_argument("Number of paths must be at least 2.");
    }

    std::mt19937_64 generator(seed);
    std::normal_distribution<double> standard_normal(0.0, 1.0);

    const double drift =
        (p.risk_free_rate - 0.5 * p.volatility * p.volatility) * p.maturity;
    const double diffusion = p.volatility * std::sqrt(p.maturity);
    const double discount = std::exp(-p.risk_free_rate * p.maturity);

    RunningStatistics call_stats;
    RunningStatistics put_stats;

    const auto start = std::chrono::steady_clock::now();

    for (std::uint64_t path = 0; path < paths; ++path) {
        // One independent standard-normal draw drives each simulated path.
        const double z = standard_normal(generator);

        // Exact terminal-value solution for the constant-parameter GBM model.
        const double terminal_spot =
            p.spot * std::exp(drift + diffusion * z);

        const double call_payoff =
            discount * std::max(terminal_spot - p.strike, 0.0);
        const double put_payoff =
            discount * std::max(p.strike - terminal_spot, 0.0);

        call_stats.add(call_payoff);
        put_stats.add(put_payoff);
    }

    const auto stop = std::chrono::steady_clock::now();
    const std::chrono::duration<double> elapsed = stop - start;

    BenchmarkResult result;
    result.paths = paths;
    result.seed = seed;
    result.elapsed_seconds = elapsed.count();
    result.paths_per_second =
        result.elapsed_seconds > 0.0
            ? static_cast<double>(paths) / result.elapsed_seconds
            : 0.0;
    result.call = make_pricing_result(call_stats, black_scholes_call(p));
    result.put = make_pricing_result(put_stats, black_scholes_put(p));
    return result;
}

void print_option_result(const char* name, const PricingResult& result) {
    std::cout << name << " option\n"
              << "  Monte Carlo price          : " << result.monte_carlo_price << '\n'
              << "  Standard error             : " << result.standard_error << '\n'
              << "  Black-Scholes reference    : " << result.black_scholes_price << '\n'
              << "  Absolute pricing error     : " << result.absolute_error << '\n'
              << "  Error / standard error     : "
              << result.error_in_standard_errors << '\n';
}

} // namespace finrisk

std::uint64_t parse_u64_argument(const char* text, const char* description) {
    const std::string value(text);
    if (value.empty() || value.front() == '-') {
        throw std::invalid_argument(
            std::string(description) + " must be a non-negative integer."
        );
    }

    std::size_t parsed_characters = 0;
    const unsigned long long parsed = std::stoull(value, &parsed_characters, 10);
    if (parsed_characters != value.size()) {
        throw std::invalid_argument(
            std::string(description) + " must contain only decimal digits."
        );
    }

    return static_cast<std::uint64_t>(parsed);
}

int main(int argc, char* argv[]) {
    try {
        if (argc > 3) {
            std::cerr << "Usage: " << argv[0] << " [number_of_paths] [seed]\n";
            return EXIT_FAILURE;
        }

        const std::uint64_t paths =
            argc >= 2
                ? parse_u64_argument(argv[1], "Number of paths")
                : finrisk::kDefaultPaths;
        const std::uint64_t seed =
            argc >= 3
                ? parse_u64_argument(argv[2], "Seed")
                : finrisk::kDefaultSeed;

        if (paths < 2) {
            throw std::invalid_argument("Number of paths must be at least 2.");
        }

        const finrisk::OptionParameters parameters;
        const finrisk::BenchmarkResult result =
            finrisk::run_monte_carlo(parameters, paths, seed);

        std::cout << std::fixed << std::setprecision(8);
        std::cout << "CPU Monte Carlo European Option Pricing\n";
        std::cout << "----------------------------------------\n";
        std::cout << "Model: Geometric Brownian Motion (one time step)\n";
        std::cout << "Spot price (S0)             : " << parameters.spot << '\n';
        std::cout << "Strike price (K)            : " << parameters.strike << '\n';
        std::cout << "Risk-free rate (r)          : " << parameters.risk_free_rate << '\n';
        std::cout << "Volatility (sigma)          : " << parameters.volatility << '\n';
        std::cout << "Maturity (T, years)         : " << parameters.maturity << '\n';
        std::cout << "Simulation paths            : " << result.paths << '\n';
        std::cout << "Random seed                 : " << result.seed << '\n';
        std::cout << "Execution time              : "
                  << result.elapsed_seconds << " s\n";
        std::cout << "Simulation throughput       : "
                  << result.paths_per_second << " paths/s\n\n";

        finrisk::print_option_result("European call", result.call);
        std::cout << '\n';
        finrisk::print_option_result("European put", result.put);

        std::cout << "\nNumerical check: the Monte Carlo estimates should approach "
                     "the Black-Scholes values as the path count increases. "
                     "The error / standard-error values describe sampling error; "
                     "they are not a deterministic pass/fail test.\n";

        return EXIT_SUCCESS;
    } catch (const std::invalid_argument& error) {
        std::cerr << "Input error: " << error.what() << '\n';
        return EXIT_FAILURE;
    } catch (const std::out_of_range& error) {
        std::cerr << "Input out of range: " << error.what() << '\n';
        return EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
