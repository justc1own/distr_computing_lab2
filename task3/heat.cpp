#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include <omp.h>

struct Grid {
    int n;
    std::size_t width;
    double h;
    double boundary_temperature;
    std::vector<double> u;
    std::vector<double> f;

    std::size_t index(int i, int j) const {
        return static_cast<std::size_t>(i) * width + j;
    }
};

struct SolveResult {
    int iterations = 0;
    double max_change = 0.0;
    bool converged = false; // true, если достигнута сходимость
};

Grid make_grid(int n, double boundary_temperature) {
    const std::size_t width = static_cast<std::size_t>(n) + 2;
    if (width > std::vector<double>().max_size() / width) {
        throw std::length_error("Grid is too large.");
    }
    Grid grid{n, width, 1.0 / (n + 1), boundary_temperature,
              std::vector<double>(width * width, boundary_temperature),
              std::vector<double>(width * width, 0.0)};

    // Проверочный пример: точное решение c + sin(pi*x)*sin(pi*y).
    const double pi = std::acos(-1.0);
    for (int i = 1; i <= n; ++i) {
        for (int j = 1; j <= n; ++j) {
            const double x = j * grid.h;
            const double y = i * grid.h;
            grid.f[grid.index(i, j)] = -2.0 * pi * pi
                * std::sin(pi * x) * std::sin(pi * y);
        }
    }
    return grid;
}

// Включительные границы прямоугольника; обход по строкам.
double update_block(Grid& grid, int first_i, int last_i,
                    int first_j, int last_j) {
    double max_change = 0.0;
    for (int i = first_i; i <= last_i; ++i) {
        for (int j = first_j; j <= last_j; ++j) {
            const std::size_t k = grid.index(i, j);
            const double old_value = grid.u[k];
            const double new_value = 0.25 * (
                grid.u[k - grid.width] + grid.u[k + grid.width]
                + grid.u[k - 1] + grid.u[k + 1]
                - grid.h * grid.h * grid.f[k]);
            grid.u[k] = new_value;
            max_change = std::max(max_change, std::abs(new_value - old_value));
        }
    }
    return max_change;
}

SolveResult solve_sequential(Grid& grid, double epsilon, int max_iterations) {
    SolveResult result;
    while (result.iterations < max_iterations) {
        result.max_change = update_block(grid, 1, grid.n, 1, grid.n);
        ++result.iterations;
        if (result.max_change < epsilon) {
            result.converged = true;
            break;
        }
    }
    return result;
}

SolveResult solve_parallel(Grid& grid, double epsilon, int max_iterations,
                           int block_size, int threads) {
    const int blocks = 1 + (grid.n - 1) / block_size;
    SolveResult result;
    double max_change = 0.0;
    bool stop = false;

    #pragma omp parallel num_threads(threads) shared(grid, result, max_change, stop)
    {
        while (true) {
            #pragma omp single
            {
                max_change = 0.0;
            }

            // У всех блоков одной волны одинаковая сумма индексов.
            for (int wave = 0; wave < 2 * blocks - 1; ++wave) {
                const int first_row = std::max(0, wave - (blocks - 1));
                const int last_row = std::min(blocks - 1, wave);

                #pragma omp for schedule(static) reduction(max:max_change)
                for (int block_i = first_row; block_i <= last_row; ++block_i) {
                    const int block_j = wave - block_i;
                    const int first_i = 1 + block_i * block_size;
                    const int first_j = 1 + block_j * block_size;
                    const int last_i = first_i + std::min(block_size, grid.n - first_i + 1) - 1;
                    const int last_j = first_j + std::min(block_size, grid.n - first_j + 1) - 1;

                    max_change = std::max(max_change,
                        update_block(grid, first_i, last_i, first_j, last_j));
                }
            }

            #pragma omp single
            {
                ++result.iterations;
                result.max_change = max_change;
                result.converged = max_change < epsilon;
                stop = result.converged || result.iterations >= max_iterations;
            }
            if (stop) {
                break;
            }
        }
    }
    return result;
}

double maximum_solution_error(const Grid& grid) {
    const double pi = std::acos(-1.0);
    double error = 0.0;
    for (int i = 1; i <= grid.n; ++i) {
        for (int j = 1; j <= grid.n; ++j) {
            const double exact = grid.boundary_temperature
                + std::sin(pi * j * grid.h) * std::sin(pi * i * grid.h);
            error = std::max(error, std::abs(grid.u[grid.index(i, j)] - exact));
        }
    }
    return error;
}

double maximum_difference(const Grid& first, const Grid& second) {
    double difference = 0.0;
    for (std::size_t k = 0; k < first.u.size(); ++k) {
        difference = std::max(difference, std::abs(first.u[k] - second.u[k]));
    }
    return difference;
}

void print_result(const char* label, const SolveResult& result,
                  const Grid& grid, double seconds) {
    std::cout << label << ":\n"
              << "  Iterations: " << result.iterations << '\n'
              << "  Converged: " << (result.converged ? "yes" : "no") << '\n'
              << "  Maximum change: " << result.max_change << '\n'
              << "  Maximum error against exact solution: " << maximum_solution_error(grid) << '\n'
              << "  Time (s): " << seconds << '\n';
}

int main() {
    int n, block_size, threads, max_iterations;
    double epsilon, boundary_temperature;
    std::cout << "Enter N, block size, threads, epsilon, max iterations, boundary temperature: ";
    if (!(std::cin >> n >> block_size >> threads >> epsilon
                   >> max_iterations >> boundary_temperature)
        || n <= 0 || n > (std::numeric_limits<int>::max() - 2) / 2
        || block_size <= 0 || threads <= 0 || max_iterations <= 0
        || !std::isfinite(epsilon) || epsilon <= 0.0
        || !std::isfinite(boundary_temperature)) {
        std::cerr << "Expected positive sizes, threads, epsilon and iteration limit; finite temperature.\n";
        return 1;
    }

    omp_set_dynamic(0);
    try {
        Grid sequential_grid = make_grid(n, boundary_temperature);
        Grid parallel_grid = sequential_grid;

        const double sequential_start = omp_get_wtime();
        const SolveResult sequential = solve_sequential(sequential_grid, epsilon, max_iterations);
        const double sequential_seconds = omp_get_wtime() - sequential_start;

        const double parallel_start = omp_get_wtime();
        const SolveResult parallel = solve_parallel(parallel_grid, epsilon, max_iterations,
                                                    block_size, threads);
        const double parallel_seconds = omp_get_wtime() - parallel_start;

        std::cout << std::setprecision(15)
                  << "N: " << n << '\n'
                  << "Block size: " << block_size << '\n'
                  << "Requested threads: " << threads << '\n';
        print_result("Sequential", sequential, sequential_grid, sequential_seconds);
        print_result("Parallel", parallel, parallel_grid, parallel_seconds);
        std::cout << "Maximum difference between versions: "
                  << maximum_difference(sequential_grid, parallel_grid) << '\n';
        if (parallel_seconds > 0.0) {
            const double speedup = sequential_seconds / parallel_seconds;
            std::cout << "Speedup: " << speedup << '\n'
                      << "Efficiency (%): " << 100.0 * speedup / threads << '\n';
        }
        return sequential.converged && parallel.converged ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
