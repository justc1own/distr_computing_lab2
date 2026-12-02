#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>

#include <omp.h>

using Count = std::uint64_t;

Count count_hits_sequential(Count attempts, std::uint64_t seed) {
    std::mt19937_64 generator(seed);
    std::uniform_real_distribution<double> coordinate(-1.0, 1.0);
    Count hits = 0;

    for (Count i = 0; i < attempts; ++i) {
        const double x = coordinate(generator);
        const double y = coordinate(generator);
        if (x * x + y * y <= 1.0) {
            ++hits;
        }
    }
    return hits;
}

Count count_hits_parallel(Count attempts, int requested_threads,
                          std::uint64_t seed) {
    Count hits = 0;

    #pragma omp parallel num_threads(requested_threads) reduction(+:hits) 
    {
        const int thread_id = omp_get_thread_num();
        
        std::mt19937_64 generator(seed + static_cast<std::uint64_t>(thread_id));
        std::uniform_real_distribution<double> coordinate(-1.0, 1.0);

        #pragma omp for schedule(static)
        for (Count i = 0; i < attempts; ++i) {
            const double x = coordinate(generator);
            const double y = coordinate(generator);
            if (x * x + y * y <= 1.0) {
                ++hits;
            }
        }
    } 

    return hits;
}

void print_result(const char* label, Count hits, Count attempts, double seconds) {
    const double estimate = 4.0 * static_cast<double>(hits)
                            / static_cast<double>(attempts);
    const double reference_pi = std::acos(-1.0);

    std::cout << label << '\n'
              << "  Hits: " << hits << '\n'
              << "  Pi estimate: " << estimate << '\n'
              << "  Absolute error: " << std::abs(estimate - reference_pi) << '\n'
              << "  Time (s): " << seconds << '\n';
}

int main() {
    std::int64_t input_attempts;
    int requested_threads;
    std::cout << "Enter number of attempts N and number of threads p: ";
    if (!(std::cin >> input_attempts >> requested_threads)
        || input_attempts <= 0 || requested_threads <= 0) {
        std::cerr << "N and p must be positive integers.\n";
        return 1;
    }

    const Count attempts = static_cast<Count>(input_attempts);
    constexpr std::uint64_t seed = 42;
    omp_set_dynamic(0);

    const double sequential_start = omp_get_wtime();
    const Count sequential_hits = count_hits_sequential(attempts, seed);
    const double sequential_seconds = omp_get_wtime() - sequential_start;

    const double parallel_start = omp_get_wtime();
    const Count parallel_hits = count_hits_parallel(
        attempts, requested_threads, seed);
    const double parallel_seconds = omp_get_wtime() - parallel_start;

    std::cout << std::setprecision(12)
              << "N: " << attempts << ", seed: " << seed << '\n'
              << "Requested threads: " << requested_threads << '\n';
    print_result("Sequential:", sequential_hits, attempts, sequential_seconds);
    print_result("Parallel:", parallel_hits, attempts, parallel_seconds);
}
