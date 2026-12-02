#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>

#include <omp.h>

#include "generators.hpp"

using Count = std::uint64_t;
constexpr Count SAMPLE_BLOCK_SIZE = 4096;

struct OptionParameters {
    double spot; // цена базового актива (S0)
    double strike; // цена исполнения опциона (K)
    double rate; // безрисковая процентная ставка (r)
    double volatility; // волатильность базового актива (sigma)
    double maturity; // время до истечения опциона (T)
};

double normal_cdf(double x) { // стандартная нормальная кумулятивная функция распределения
    return 0.5 * std::erfc(-x / std::sqrt(2.0)); 
}

double inverse_normal_cdf(double probability) {
    if (!(probability >= 0.0 && probability <= 1.0)) {
        throw std::invalid_argument("Probability must be between 0 and 1.");
    }
    if (probability == 0.0) {
        return -std::numeric_limits<double>::infinity();
    }
    if (probability == 1.0) {
        return std::numeric_limits<double>::infinity();
    }

    // Аппроксимация Аклама и один уточняющий шаг метода Хэлли.
    constexpr double a[] = {-3.969683028665376e+01, 2.209460984245205e+02,
                            -2.759285104469687e+02, 1.383577518672690e+02,
                            -3.066479806614716e+01, 2.506628277459239e+00};
    constexpr double b[] = {-5.447609879822406e+01, 1.615858368580409e+02,
                            -1.556989798598866e+02, 6.680131188771972e+01,
                            -1.328068155288572e+01};
    constexpr double c[] = {-7.784894002430293e-03, -3.223964580411365e-01,
                            -2.400758277161838e+00, -2.549732539343734e+00,
                             4.374664141464968e+00, 2.938163982698783e+00};
    constexpr double d[] = {7.784695709041462e-03, 3.224671290700398e-01,
                            2.445134137142996e+00, 3.754408661907416e+00};

    const double tail_probability = std::min(probability, 1.0 - probability);
    double z;
    if (tail_probability < 0.02425) {
        const double q = std::sqrt(-2.0 * std::log(tail_probability));
        z = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    } else {
        const double q = tail_probability - 0.5;
        const double r = q * q;
        z = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
    }

    const double density = std::exp(-0.5 * z * z) / std::sqrt(2.0 * std::acos(-1.0));
    const double correction = (normal_cdf(z) - tail_probability) / density;
    z -= correction / (1.0 + 0.5 * z * correction);
    return probability <= 0.5 ? z : -z;
}

double black_scholes_call(const OptionParameters& parameters) {
    if (parameters.maturity == 0.0) {
        return std::max(parameters.spot - parameters.strike, 0.0);
    }

    const double discounted_strike = parameters.strike
        * std::exp(-parameters.rate * parameters.maturity);
    if (parameters.volatility == 0.0) {
        return std::max(parameters.spot - discounted_strike, 0.0);
    }

    const double sigma_sqrt_t = parameters.volatility * std::sqrt(parameters.maturity);
    const double d1 = (std::log(parameters.spot / parameters.strike)
                      + (parameters.rate + 0.5 * parameters.volatility * parameters.volatility)
                        * parameters.maturity) / sigma_sqrt_t;
    const double d2 = d1 - sigma_sqrt_t;

    return parameters.spot * normal_cdf(d1) - discounted_strike * normal_cdf(d2);
}

double mcg59_block_sum(const OptionParameters& parameters, Count attempts,
                       Count block, std::uint64_t seed, double drift, double diffusion) { // вычислить сумму выплат для блока случайных чисел, сгенерированных MCG59
    const Count begin = block * SAMPLE_BLOCK_SIZE;
    const Count end = std::min(attempts, begin + SAMPLE_BLOCK_SIZE);
    MCG59 generator(seed, begin);
    double sum = 0.0;

    for (Count i = begin; i < end; ++i) {
        const double z = inverse_normal_cdf(generator.next());
        const double terminal_price = parameters.spot * std::exp(drift + diffusion * z);
        sum += std::max(terminal_price - parameters.strike, 0.0);
    }
    return sum;
}

double monte_carlo_mcg59(const OptionParameters& parameters, Count attempts,
                         std::uint64_t seed, bool parallel, int threads) { // оценить цену опциона методом Монте-Карло с использованием генератора MCG59
    if (parameters.maturity == 0.0 || parameters.volatility == 0.0) {
        return black_scholes_call(parameters);
    }

    const double drift = (parameters.rate - 0.5 * parameters.volatility * parameters.volatility)
                         * parameters.maturity;
    const double diffusion = parameters.volatility * std::sqrt(parameters.maturity);
    const Count block_count = 1 + (attempts - 1) / SAMPLE_BLOCK_SIZE;
    double sum = 0.0;

    if (parallel) {
        #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:sum)
        for (Count block = 0; block < block_count; ++block) {
            sum += mcg59_block_sum(parameters, attempts, block, seed, drift, diffusion);
        }
    } else {
        for (Count block = 0; block < block_count; ++block) {
            sum += mcg59_block_sum(parameters, attempts, block, seed, drift, diffusion);
        }
    }

    return std::exp(-parameters.rate * parameters.maturity)
           * sum / static_cast<double>(attempts);
}

double sobol_block_sum(const OptionParameters& parameters, Count attempts,
                       Count block, double drift, double diffusion) {
    const Count begin = block * SAMPLE_BLOCK_SIZE;
    const Count end = std::min(attempts, begin + SAMPLE_BLOCK_SIZE);
    Sobol1D generator(begin);
    double sum = 0.0;

    for (Count i = begin; i < end; ++i) {
        const double probability = generator.next();
        if (probability == 0.0) {
            // Предел выплаты равен нулю; эта точка по-прежнему учитывается в N.
            continue;
        }
        const double z = inverse_normal_cdf(probability);
        const double terminal_price = parameters.spot * std::exp(drift + diffusion * z);
        sum += std::max(terminal_price - parameters.strike, 0.0);
    }
    return sum;
}

double quasi_monte_carlo_sobol(const OptionParameters& parameters, Count attempts,
                              bool parallel, int threads) {
    if (parameters.maturity == 0.0 || parameters.volatility == 0.0) {
        return black_scholes_call(parameters);
    }

    const double drift = (parameters.rate - 0.5 * parameters.volatility * parameters.volatility)
                         * parameters.maturity;
    const double diffusion = parameters.volatility * std::sqrt(parameters.maturity);
    const Count block_count = 1 + (attempts - 1) / SAMPLE_BLOCK_SIZE;
    double sum = 0.0;

    if (parallel) {
        #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:sum)
        for (Count block = 0; block < block_count; ++block) {
            sum += sobol_block_sum(parameters, attempts, block, drift, diffusion);
        }
    } else {
        for (Count block = 0; block < block_count; ++block) {
            sum += sobol_block_sum(parameters, attempts, block, drift, diffusion);
        }
    }

    return std::exp(-parameters.rate * parameters.maturity)
           * sum / static_cast<double>(attempts);
}

void print_performance(const char* generator, double sequential_seconds,
                        double parallel_seconds, int threads) {
    if (parallel_seconds > 0.0) {
        const double speedup = sequential_seconds / parallel_seconds;
        std::cout << generator << " speedup: " << speedup << '\n'
                  << generator << " efficiency (%): " << 100.0 * speedup / threads << '\n';
    }
}

int main() {
    OptionParameters parameters{};
    std::cout << "Enter S0 K r sigma T: ";
    if (!(std::cin >> parameters.spot >> parameters.strike >> parameters.rate
                   >> parameters.volatility >> parameters.maturity)) {
        std::cerr << "Expected five numbers: S0 K r sigma T.\n";
        return 1;
    }

    if (!std::isfinite(parameters.spot) || !std::isfinite(parameters.strike)
        || !std::isfinite(parameters.rate) || !std::isfinite(parameters.volatility)
        || !std::isfinite(parameters.maturity) || parameters.spot <= 0.0
        || parameters.strike <= 0.0 || parameters.volatility < 0.0
        || parameters.maturity < 0.0) {
        std::cerr << "Parameters must be finite; S0 and K positive; sigma and T nonnegative.\n";
        return 1;
    }

    const double reference_price = black_scholes_call(parameters);
    std::cout << std::setprecision(15)
              << "Black-Scholes call price: " << reference_price << '\n';

    std::int64_t input_attempts;
    int threads;
    std::cout << "Enter N and p: ";
    if (!(std::cin >> input_attempts >> threads) || input_attempts <= 0
        || input_attempts > (std::int64_t{1} << 57) || threads <= 0) {
        std::cerr << "N must be between 1 and 2^57; p must be positive.\n";
        return 1;
    }

    const Count attempts = static_cast<Count>(input_attempts);
    constexpr std::uint64_t seed = 1;
    omp_set_dynamic(0);

    const double sequential_start = omp_get_wtime();
    const double sequential_price = monte_carlo_mcg59(parameters, attempts, seed, false, 1);
    const double sequential_seconds = omp_get_wtime() - sequential_start;

    const double parallel_start = omp_get_wtime();
    const double parallel_price = monte_carlo_mcg59(parameters, attempts, seed, true, threads);
    const double parallel_seconds = omp_get_wtime() - parallel_start;

    const double sobol_sequential_start = omp_get_wtime();
    const double sobol_sequential_price = quasi_monte_carlo_sobol(parameters, attempts, false, 1);
    const double sobol_sequential_seconds = omp_get_wtime() - sobol_sequential_start;

    const double sobol_parallel_start = omp_get_wtime();
    const double sobol_parallel_price = quasi_monte_carlo_sobol(parameters, attempts, true, threads);
    const double sobol_parallel_seconds = omp_get_wtime() - sobol_parallel_start;

    std::cout << "MCG59 seed: " << seed << '\n'
              << "Sample block size: " << SAMPLE_BLOCK_SIZE << '\n'
              << "N: " << attempts << '\n'
              << "Requested threads: " << threads << '\n'
              << "MCG59 sequential price: " << sequential_price << '\n'
              << "Sequential absolute error: " << std::abs(sequential_price - reference_price) << '\n'
              << "Sequential time (s): " << sequential_seconds << '\n'
              << "MCG59 parallel price: " << parallel_price << '\n'
              << "Parallel absolute error: " << std::abs(parallel_price - reference_price) << '\n'
              << "Parallel time (s): " << parallel_seconds << '\n'
              << "Sobol sequential price: " << sobol_sequential_price << '\n'
              << "Sobol sequential absolute error: " << std::abs(sobol_sequential_price - reference_price) << '\n'
              << "Sobol sequential time (s): " << sobol_sequential_seconds << '\n'
              << "Sobol parallel price: " << sobol_parallel_price << '\n'
              << "Sobol parallel absolute error: " << std::abs(sobol_parallel_price - reference_price) << '\n'
              << "Sobol parallel time (s): " << sobol_parallel_seconds << '\n';

    if (parameters.maturity > 0.0 && parameters.volatility > 0.0) {
        print_performance("MCG59", sequential_seconds, parallel_seconds, threads);
        print_performance("Sobol", sobol_sequential_seconds, sobol_parallel_seconds, threads);
    }
    return 0;
}
